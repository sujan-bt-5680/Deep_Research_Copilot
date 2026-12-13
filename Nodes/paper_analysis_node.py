from langchain_google_genai import ChatGoogleGenerativeAI
from Nodes.state import ResearchState


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    timeout=30,
    max_retries=1
)


def paper_analysis(state: ResearchState):

    question = state["question"]
    task = state["task"]

    prompt = f"""
    You are an Academic Paper Analysis Specialist.

    Original Research Question:
    {question}

    Your Assigned Task:
    {task}

    Instructions:
    - Search for and analyze relevant academic papers
    - Focus on peer-reviewed research and scientific literature
    - Extract key findings, methodologies, and conclusions
    - Cite specific papers with titles, authors, and publication years
    - Identify gaps in current research
    - Do not invent information or cite non-existent papers

    Provide a concise research report based on academic literature.
    """

    response = llm.invoke(prompt)

    return {
        "paper_results": [
            {
                "task": task,
                "research": response.content,
                "sources": []
            }
        ]
    }