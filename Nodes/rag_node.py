
from rag.vectorstore import retrieve_documents
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import logging
import time

from langchain_core.exceptions import LangChainException

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


from langchain_groq import ChatGroq



llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=2048,
    api_key=os.getenv("GROQ_API_KEY")
)


def rag_research(state):

    print("\n========== RAG RESEARCH STARTED ==========")

    # --------------------------------
    # STEP 0: Validate input
    # --------------------------------

    try:
        question = state["question"]
        task = state["task"]

        if not question or not task:
            raise ValueError("Question or research task is empty.")

    except (KeyError, TypeError, ValueError) as e:

        logger.exception("Invalid research state")

        return {
            "rag_results": [{
                "task": state.get("task", ""),
                "research": f"Input validation failed: {str(e)}",
                "sources": [],
                "status": "failed"
            }]
        }

    # --------------------------------
    # STEP 1: Retrieve documents
    # --------------------------------

    print("\n[1] Retrieving documents...")

    try:

        retrieved_docs = retrieve_documents(task, k=4)

        if not retrieved_docs:

            logger.warning("No relevant documents found.")

            return {
                "rag_results": [{
                    "task": task,
                    "research": "No relevant information found in the knowledge base.",
                    "sources": [],
                    "status": "no_results"
                }]
            }

        print("Retrieved documents:", len(retrieved_docs))

    except Exception as e:

        logger.exception("Document retrieval failed")

        return {
            "rag_results": [{
                "task": task,
                "research": f"Document retrieval failed: {str(e)}",
                "sources": [],
                "status": "failed"
            }]
        }

    # --------------------------------
    # STEP 2: Extract context
    # --------------------------------

    try:

        context = "\n\n".join(
            doc.page_content for doc in retrieved_docs
            if doc.page_content
        )

        if not context.strip():
            raise ValueError("Retrieved documents contain no text.")

        print("\n[2] Context extracted")
        print("Context length:", len(context))

    except Exception as e:

        logger.exception("Context extraction failed")

        return {
            "rag_results": [{
                "task": task,
                "research": f"Context extraction failed: {str(e)}",
                "sources": [],
                "status": "failed"
            }]
        }

    # --------------------------------
    # STEP 3: Extract sources
    # --------------------------------

    try:

         # STEP 3: Extract sources

        sources = [
    {
        "title": doc.metadata.get("title", ""),
        "document": doc.metadata.get("source", ""),
        "page": doc.metadata.get("page"),
        "topic": doc.metadata.get("topic"),
        "content": doc.page_content[:1500]
    }
    for doc in retrieved_docs
]

    except Exception as e:

        logger.exception("Source extraction failed")

        sources = []

    # --------------------------------
    # STEP 4: Create prompt
    # --------------------------------

    prompt = f"""
You are an Internal Knowledge Research Specialist.

Original Research Question:
{question}

Your Assigned Research Task:
{task}

Retrieved Knowledge:
{context}

Instructions:
- Answer using the retrieved knowledge.
- Focus on information relevant to the assigned task.
- Do not invent facts.
- Mention when information is insufficient.
- Preserve relevant source references.

Provide a concise research report.
"""

    print("\n[3] Sending prompt to Groq...")
    print("Prompt length:", len(prompt))

    # --------------------------------
    # STEP 5: Invoke LLM with retry
    # --------------------------------

    research = None

    for attempt in range(3):

        try:

            response = llm.invoke(prompt)

            research = response.content

            if isinstance(research, list):

                research = "\n".join(
                    block.get("text", "")
                    for block in research
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                )

            if not isinstance(research, str) or not research.strip():
                raise ValueError("LLM returned an empty response.")

            print("\n[4] OpenRouter response received!")

            break

        except Exception as e:

            logger.exception(
                "OpenRouter attempt %s failed",
                attempt + 1
            )

            if attempt == 2:

                return {
                    "rag_results": [{
                        "task": task,
                        "research": f"LLM generation failed after 3 attempts: {str(e)}",
                        "sources": sources,
                        "status": "failed"
                    }]
                }

            wait_time = 2 ** attempt

            print(f"Retrying in {wait_time} seconds...")

            time.sleep(wait_time)

    # --------------------------------
    # STEP 6: Return results
    # --------------------------------

    print("\n========== GENERATED RESEARCH ==========")
    print(research)

    return {
        "rag_results": [{
            "task": task,
            "research": research,
            "sources": sources,
            "status": "success"
        }]
    }
