
from Nodes.state import ResearchState


def initialize_query(state: ResearchState) -> dict:
    """
    Initialize the research workflow.
    """

    return {
        "research_plan": [],
        "research_tasks": [],
        "web_results": [],
        "rag_results": [],
        "paper_results": [],
        "evidence": [],
        "evidence_score": 0.0,
        "research_sufficient": False,
        "final_report": "",
        "citation_results": [],
        "human_feedback": "",
        "approved": False,
        "retry_count": 0
    }
