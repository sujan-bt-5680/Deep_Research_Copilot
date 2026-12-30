from Nodes.state import ResearchState
from Nodes.remember import remember_node

def approval_router(state: ResearchState):

    approved = state.get("approved", False)

    if approved:
        return "remember_node"

    return "coordinator"