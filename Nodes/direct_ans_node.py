from langchain_groq import ChatGroq
from Nodes.state import ResearchState
from dotenv import load_dotenv
import os

load_dotenv()
# Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=2048,
    api_key=os.getenv("GROQ_API_KEY")
)


def direct_answer_node(state: ResearchState):

    question = state["question"]

    print("\n[DIRECT ANSWER] Generating response...", flush=True)

    prompt = f"""
    You are a helpful AI research assistant.

    Answer the user's question clearly and accurately.

    Instructions:
    - Keep the answer concise.
    - Explain technical concepts simply.
    - Use examples when helpful.
    - Do not generate an unnecessarily long research report.
    - If you are uncertain about a fact, acknowledge it.
    
    User question:
    {question}
    """

    response = llm.invoke(prompt)

    answer = response.content

    return {
        "final_report": answer,
        "query_type": "simple"
    }
