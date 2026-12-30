
import os
import time
import hashlib

from tavily import TavilyClient
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ConfigDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage

from Nodes.state import ResearchState


load_dotenv()


# ==========================================
# 1. INITIALIZE CLIENTS
# ==========================================

tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_output_tokens=2048,
    timeout=90,
    max_retries=2
)


# ==========================================
# 2. PYDANTIC OUTPUT SCHEMAS
# ==========================================

class SourceSupport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(
        description="ID of the original source supporting this claim"
    )

    supporting_excerpt: str = Field(
        description="An exact quotation copied from the source content"
    )


class SupportedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_title: str
    claim: str

    supporting_sources: list[SourceSupport]


class WebResearchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[SupportedClaim]


structured_llm = llm.with_structured_output(WebResearchOutput)


# ==========================================
# 3. TAVILY SEARCH WITH RETRY
# ==========================================

def search_web(query, max_retries=3):

    for attempt in range(max_retries):

        try:
            return tavily.search(
                query=query,
                max_results=5
            )

        except Exception as e:

            print(f"Tavily attempt {attempt + 1} failed: {e}")

            if attempt == max_retries - 1:
                raise

            time.sleep(2 ** attempt)


# ==========================================
# 4. GEMINI ANALYSIS WITH RETRY
# ==========================================

def analyze_with_gemini(prompt, max_retries=3):

    for attempt in range(max_retries):

        try:
            return structured_llm.invoke(prompt)

        except Exception as e:

            print(f"Gemini attempt {attempt + 1} failed: {e}")

            if attempt == max_retries - 1:
                raise

            time.sleep(2 ** attempt)


# ==========================================
# 5. HELPER: NORMALIZE TEXT
# ==========================================

def normalize_text(text):

    return " ".join((text or "").split())


# ==========================================
# 6. WEB RESEARCH NODE
# ==========================================

def web_research(state: ResearchState):

    print("\n========== WEB RESEARCH STARTED ==========")

    question = state["question"]
    task = state["task"]

    try:

        # ----------------------------------
        # STEP 1: SEARCH WEB
        # ----------------------------------

        search_results = search_web(task)

        results = search_results.get("results", [])

        if not results:

            research = "No relevant web search results found."

            return {
                "web_results": [{
                    "task": task,
                    "research": research,
                    "sources": [],
                    "source_evidence": [],
                    "error": None
                }],

                "messages": [
                    AIMessage(
                        content=(
                            f"Web research completed, but no results "
                            f"were found for the task:\n{task}"
                        )
                    )
                ]
            }

        # ----------------------------------
        # STEP 2: STORE ORIGINAL SOURCES
        # ----------------------------------

        source_records = []

        for index, result in enumerate(results, start=1):

            url = result.get("url", "")
            title = result.get("title", "")
            content = result.get("content") or ""

            # Generate a stable ID for this search result.
            source_hash = hashlib.sha256(
                f"{task}|{url}|{index}".encode()
            ).hexdigest()[:12]

            source_id = f"WEB_{source_hash}"

            source_records.append({
                "source_id": source_id,
                "title": title,
                "url": url,
                "content": content
            })

        # Map each ID to its original source.
        source_registry = {
            source["source_id"]: source
            for source in source_records
        }

        # ----------------------------------
        # STEP 3: PREPARE LLM INPUT
        # ----------------------------------

        formatted_results = []

        for source in source_records:

            formatted_results.append({
                "source_id": source["source_id"],
                "title": source["title"],
                "url": source["url"],
                "content": source["content"][:1500]
            })

        # ----------------------------------
        # STEP 4: PREPARE PROMPT
        # ----------------------------------

        prompt = f"""
You are a Web Research Specialist.

Original Research Question:
{question}

Assigned Research Task:
{task}

Available Sources:
{formatted_results}

Instructions:

1. Extract important factual claims.
2. Each claim must be supported by at least one provided source.
3. Return the source_id of every source supporting the claim.
4. Copy a short, exact supporting excerpt from each source.
5. Never invent source IDs, URLs, titles, or excerpts.
6. Do not use outside knowledge.
7. If a source does not support a claim, do not associate it.
8. Do not create claims when the evidence is insufficient.

Return the claims using the required structured output.
"""

        # ----------------------------------
        # STEP 5: GEMINI ANALYSIS
        # ----------------------------------

        print("Sending sources to Gemini...")

        response = analyze_with_gemini(prompt)

        # ----------------------------------
        # STEP 6: RESOLVE SOURCE IDs
        # ----------------------------------

        source_evidence = []

        for claim in response.claims:

            for support in claim.supporting_sources:

                source = source_registry.get(
                    support.source_id
                )

                # Reject unknown source IDs.
                if source is None:

                    print(
                        "Invalid source ID:",
                        support.source_id
                    )

                    continue

                excerpt = support.supporting_excerpt.strip()

                # Check whether the excerpt exists in
                # the original Tavily content.
                excerpt_verified = (
                    bool(excerpt)
                    and normalize_text(excerpt)
                    in normalize_text(source["content"])
                )

                if not excerpt_verified:

                    print(
                        "WARNING: Excerpt not found exactly:",
                        support.source_id
                    )

                # Keep the claim and its original source together.
                source_evidence.append({

                    "claim_title": claim.claim_title,
                    "claim": claim.claim,

                    "source_id": source["source_id"],
                    "source_type": "web",

                    "title": source["title"],
                    "url": source["url"],

                    "document": None,
                    "page": None,
                    "chunk_id": None,

                    "supporting_excerpt": excerpt,
                    "excerpt_verified": excerpt_verified,

                    # Original content for citation auditing.
                    "content": source["content"]
                })

        # ----------------------------------
        # STEP 7: CREATE RESEARCH TEXT
        # ----------------------------------

        research = "\n\n".join(
            f"{claim.claim_title}\n{claim.claim}"
            for claim in response.claims
        )

        # ----------------------------------
        # STEP 8: CREATE MESSAGE
        # ----------------------------------

        message = AIMessage(
            content=(
                f"Web research completed successfully.\n\n"
                f"Task: {task}\n\n"
                f"Research findings:\n{research}\n\n"
                f"Sources collected: {len(source_records)}\n"
                f"Evidence mappings: {len(source_evidence)}"
            )
        )

        # ----------------------------------
        # STEP 9: RETURN RESULTS
        # ----------------------------------

        print("Web research completed!")

        return {
            "web_results": [{
                "task": task,

                "research": research,

                # Keep original source metadata.
                "sources": source_records,

                # Claim-to-source mapping.
                "source_evidence": source_evidence,

                "error": None
            }],

            "messages": [message]
        }

    except Exception as e:

        print(f"WEB RESEARCH FAILED: {e}")

        return {
            "web_results": [{
                "task": task,
                "research": "",
                "sources": [],
                "source_evidence": [],
                "error": str(e)
            }],

            "messages": [
                AIMessage(
                    content=(
                        f"Web research failed for the task:\n"
                        f"{task}\n\n"
                        f"Error: {str(e)}"
                    )
                )
            ]
        }
