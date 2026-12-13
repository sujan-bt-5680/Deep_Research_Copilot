
from Nodes.state import ResearchState
def query_router_node(state:ResearchState):

    question = state["question"].lower()

    complex_keywords = [
        "compare",
        "analyze",
        "comprehensive",
        "research",
        "evaluate",
        "impact",
        "architecture",
        "with references"
        "detail"
    ]

    if any(word in question for word in complex_keywords):
        return {"query_type": "complex"}

    return {"query_type": "simple"}


def route_query(state:ResearchState):
    

    if state["query_type"] == "simple":
        return "direct_answer_node"

    return "coordinator"
