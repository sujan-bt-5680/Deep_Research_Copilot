
from Nodes.state import ResearchState


def citation_router(state: ResearchState):

    citation_valid = state.get("citation_valid", False)

    retry_count = state.get("retry_count", 0)

    # All citations are valid
    if citation_valid:
        return "human_review"

    # Allow maximum 2 revisions
    if retry_count < 1:
        return "synthesize_report"

    # Maximum retries reached
    return "human_review"
