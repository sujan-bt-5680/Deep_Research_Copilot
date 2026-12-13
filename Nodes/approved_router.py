from Nodes.state import ResearchState

def approval_router(state: ResearchState):

    approved = state.get("approved", False)

    if approved:
        return "end"

    return "coordinator"