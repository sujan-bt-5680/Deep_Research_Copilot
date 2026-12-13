from typing import TypedDict, Annotated
import operator


class ResearchState(TypedDict):

    question: str
    query_type:str
    research_plan: list
    research_tasks: list

    web_results: Annotated[list, operator.add]
    rag_results: Annotated[list, operator.add]
    paper_results: Annotated[list, operator.add]
    
    task: str
    evidence: list
    evidence_score: float
    research_sufficient: bool
    structured_report: dict
    citation_sources: list
    final_report: str

    citation_valid: bool
    invalid_citations: list[str]
    citation_audit_feedback: str
    

    human_feedback: str
    approved: bool

    retry_count: int