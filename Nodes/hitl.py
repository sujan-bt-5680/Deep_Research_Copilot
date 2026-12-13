from langgraph.types import interrupt
from Nodes.state import ResearchState

def human_review(state:ResearchState):

    print("\n========== HUMAN REVIEW ==========")

    report = state["final_report"]

    print("\nGenerated Research Report:\n")
    print(report)

    # Pause graph execution and request human input
    human_response = interrupt({
        "report": report,
        "message": "Please review the research report.",
        "options": ["approve", "reject"]
    })

    approved = human_response["approved"]
    feedback = human_response.get("feedback", "")

    return {
        "approved": approved,
        "human_feedback": feedback
    }