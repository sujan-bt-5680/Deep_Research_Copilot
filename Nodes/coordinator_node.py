
import time
from typing import Literal

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage
from dotenv import load_dotenv

from Nodes.state import ResearchState

load_dotenv()


# =====================================
# 1. Research task structure
# =====================================

class ResearchTask(BaseModel):

    agent: Literal[
        "web_research",
        "rag_research"
    ] = Field(
        description="The specialist agent responsible for this task."
    )

    task: str = Field(
        description="A specific and focused research task."
    )


# =====================================
# 2. Coordinator output structure
# =====================================

class CoordinatorOutput(BaseModel):

    research_plan: list[str] = Field(
        min_length=1,
        max_length=4,
        description="A concise step-by-step research plan."
    )

    research_tasks: list[ResearchTask] = Field(
        min_length=1,
        max_length=4,
        description="Focused research tasks assigned to available agents."
    )


# =====================================
# 3. Gemini configuration
# =====================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_output_tokens=2048,
    timeout=90,
    max_retries=2
)

coordinator_llm = llm.with_structured_output(
    CoordinatorOutput,
    method="json_schema"
)


# =====================================
# 4. Coordinator node
# =====================================

def coordinator_node(state: ResearchState) -> dict:

    question = state["question"]

    prompt = f"""
You are an intelligent research coordinator.

Your job is to divide the user's research question
into smaller tasks for specialist research agents.

Research question:
{question}

Available agents:

1. web_research:
   Finds current information from the internet.

2. rag_research:
   Searches the internal knowledge base.

Your responsibilities:

1. Create a research plan with 1-4 steps.
2. Create 2-4 focused research tasks.
3. Assign each task to the most suitable agent.
4. Avoid duplicate tasks.
5. Use only the available agents.
6. Do not answer the research question yourself.

Return both required fields:
- research_plan
- research_tasks
"""

    print(
        "[COORDINATOR] Sending request to Gemini...",
        flush=True
    )

    start = time.perf_counter()

    response = coordinator_llm.invoke(prompt)

    elapsed = time.perf_counter() - start

    print(
        f"[COORDINATOR] Response received in {elapsed:.2f} seconds",
        flush=True
    )

    print("\n[COORDINATOR] Research plan:")

    for step in response.research_plan:
        print("-", step)

    print("\n[COORDINATOR] Research tasks:")

    for task in response.research_tasks:
        print(f"- Agent: {task.agent}")
        print(f"  Task: {task.task}")

    # Convert the Pydantic response into LangGraph state updates
    tasks_text = "\n".join(
        f"- Agent: {task.agent}\n  Task: {task.task}"
        for task in response.research_tasks
    )

    return {
        "research_plan": response.research_plan,

        "research_tasks": [
            task.model_dump()
            for task in response.research_tasks
        ],

        "retry_count": state.get("retry_count", 0) + (
            1 if state.get("research_plan") else 0
        ),

        "messages": [
            AIMessage(
                content=(
                    f"Research Plan:\n"
                    f"{chr(10).join(response.research_plan)}\n\n"
                    f"Research Tasks:\n"
                    f"{tasks_text}"
                )
            )
        ]
    }
