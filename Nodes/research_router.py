from langgraph.types import Send
from Nodes.state import ResearchState


def research_router(state: ResearchState):

    return [
        Send(
            task["agent"],
            {
                "question": state["question"],
                "task": task["task"]
            }
        )
        for task in state["research_tasks"]
    ]

