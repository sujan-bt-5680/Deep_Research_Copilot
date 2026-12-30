
import json
import os

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage

from Nodes.state import ResearchState


# --------------------------------------------------
# 1. STRUCTURED OUTPUT SCHEMA
# --------------------------------------------------

class EvidenceGrade(BaseModel):

    evidence_score: float = Field(
        description="Overall research evidence score from 0 to 100.",
        ge=0,
        le=100
    )

    research_sufficient: bool = Field(
        description="Whether the collected evidence is sufficient for the research question."
    )

    feedback: str = Field(
        description="Explanation of evidence quality and weaknesses."
    )

    evidence_gaps: list[str] = Field(
        description="Important research areas that are missing or insufficiently supported."
    )


# --------------------------------------------------
# 2. INITIALIZE LLM
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=2048,
    api_key=os.getenv("GROQ_API_KEY")
)

grader_llm = llm.with_structured_output(
    EvidenceGrade,
    method="json_schema"
)


# --------------------------------------------------
# 3. PREPARE COMPACT EVIDENCE
# --------------------------------------------------

def prepare_evidence_for_grading(evidence):

    compact_evidence = []

    # Process at most 6 research results.
    for item in evidence[:6]:

        # ----------------------------------
        # A. ORIGINAL SOURCE METADATA
        # ----------------------------------

        sources = []

        for source in item.get("sources", [])[:2]:

            sources.append({

                "source_id": source.get("source_id", ""),

                "title": source.get("title", ""),

                "url": source.get("url", ""),

                "document": source.get("document", ""),

                "page": source.get("page"),

                "chunk_id": source.get("chunk_id")

            })

        # ----------------------------------
        # B. CLAIM-TO-SOURCE EVIDENCE
        # ----------------------------------

        source_evidence = []

        for evidence_item in item.get("source_evidence", [])[:4]:

            source_evidence.append({

                "claim_title": evidence_item.get("claim_title", ""),

                "claim": evidence_item.get("claim", "")[:400],

                "source_id": evidence_item.get("source_id", ""),

                "source_type": evidence_item.get("source_type", ""),

                "supporting_excerpt": evidence_item.get(
                    "supporting_excerpt", ""
                )[:350],

                "excerpt_verified": evidence_item.get(
                    "excerpt_verified", False
                ),

                "title": evidence_item.get("title", ""),

                "url": evidence_item.get("url"),

                "document": evidence_item.get("document"),

                "page": evidence_item.get("page")

            })

        # ----------------------------------
        # C. COMBINE RESEARCH INFORMATION
        # ----------------------------------

        compact_evidence.append({

            "agent": item.get("agent", ""),

            "task": item.get("task", "")[:250],

            "findings": item.get("findings", "")[:1000],

            "status": item.get("status", "unknown"),

            "sources": sources,

            "source_evidence": source_evidence

        })

    return compact_evidence


# --------------------------------------------------
# 4. EVIDENCE GRADER NODE
# --------------------------------------------------

def evidence_grader_node(state: ResearchState) -> dict:

    question = state["question"]

    research_plan = state.get("research_plan", [])

    evidence = state.get("evidence", [])

    # ----------------------------------
    # STEP 1: PREPARE COMPACT EVIDENCE
    # ----------------------------------

    compact_evidence = prepare_evidence_for_grading(
        evidence
    )

    evidence_text = json.dumps(
        compact_evidence,
        ensure_ascii=False,
        default=str
    )

    plan_text = json.dumps(
        research_plan,
        ensure_ascii=False,
        default=str
    )[:1500]

    print("\n========== EVIDENCE GRADER ==========")

    print("Original evidence items:", len(evidence))

    print("Evidence items sent:", len(compact_evidence))

    print(
        "Original evidence size:",
        len(json.dumps(evidence, default=str))
    )

    print("Compact evidence size:", len(evidence_text))

    # ----------------------------------
    # STEP 2: CREATE GRADING PROMPT
    # ----------------------------------

    prompt = f"""
You are an expert Research Evidence Evaluator.

Evaluate the quality, reliability, traceability,
and sufficiency of collected research.

ORIGINAL RESEARCH QUESTION:
{question}

RESEARCH PLAN:
{plan_text}

COLLECTED EVIDENCE:
{evidence_text}


EVALUATION CRITERIA:

1. RELEVANCE:
Does the evidence address the research question?

2. COVERAGE:
Does the research cover the important research areas
identified in the research plan?

3. CLAIM SUPPORT:
Are individual research claims supported by their
associated source excerpts?

4. SOURCE TRACEABILITY:
Can claims be traced back to original webpages
or retrieved documents?

5. EXCERPT VERIFICATION:
Are supporting excerpts found in their original
source content according to excerpt_verified?

6. SOURCE DIVERSITY:
Are useful findings collected from different
sources and research agents?

7. COMPLETENESS:
What important research areas remain unexplored?


IMPORTANT RULES:

- Do not invent evidence.
- Do not assume sources are reliable just because they exist.
- Treat excerpt_verified=True as confirmation of textual
  presence, NOT proof of semantic support.
- Treat excerpt_verified=False as a traceability warning.
- Identify claims without supporting sources.
- Identify unsupported or weakly supported findings.
- Missing source_evidence means claim-level traceability
  is unavailable in the supplied information.
- Do not automatically assume findings are false
  because source_evidence is missing.
- Do not penalize an agent that was not assigned.
- Evaluate only the supplied research information.
- Some source metadata may be unavailable.
- Do not assume omitted source content means the
  research is false.


SCORING:

0-39: Very weak evidence.
40-59: Incomplete evidence.
60-79: Reasonably useful evidence with gaps.
80-100: Strong and sufficiently complete evidence.


Set research_sufficient to true only when:

- Evidence score is at least 80.
- There are no critical research gaps.
- Important research claims have adequate supporting evidence.
- Research coverage is sufficient for the original question.


Return your evaluation using the required structured schema.
"""

    # ----------------------------------
    # STEP 3: INVOKE GRADER
    # ----------------------------------

    response = grader_llm.invoke(prompt)

    print("\n========== GRADING RESULTS ==========")

    print("Evidence score:", response.evidence_score)

    print("Research sufficient:", response.research_sufficient)

    print("Feedback:", response.feedback)

    print("Evidence gaps:", response.evidence_gaps)

    # ----------------------------------
    # STEP 4: CREATE MESSAGE
    # ----------------------------------

    gaps_text = "\n".join(
        f"- {gap}"
        for gap in response.evidence_gaps
    )

    if not gaps_text:
        gaps_text = "No major evidence gaps identified."

    message = AIMessage(
        content=(
            "Evidence Evaluation Completed.\n\n"

            f"Evidence Score: {response.evidence_score}/100\n"

            f"Research Sufficient: {response.research_sufficient}\n\n"

            f"Feedback:\n{response.feedback}\n\n"

            f"Evidence Gaps:\n{gaps_text}"
        )
    )

    # ----------------------------------
    # STEP 5: RETURN UPDATED STATE
    # ----------------------------------

    return {

        "evidence_score": response.evidence_score,

        "research_sufficient": response.research_sufficient,

        "evidence_feedback": response.feedback,

        "evidence_gaps": response.evidence_gaps,

        "messages": [
            message
        ]

    }
