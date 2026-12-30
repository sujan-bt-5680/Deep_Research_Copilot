
import time
from functools import wraps

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from Nodes.state import ResearchState

# Node imports
from langgraph.store.postgres import PostgresStore
from Nodes.direct_ans_node import direct_answer_node
from Nodes.query_node import initialize_query
from Nodes.query_router import query_router_node, route_query

from Nodes.coordinator_node import coordinator_node
from Nodes.web_research_node import web_research
from Nodes.rag_node import rag_research

from Nodes.collect_node import result_collector_node
from Nodes.evidence_grader_node import evidence_grader_node
from Nodes.synthesis_node import synthesize_report_node
from Nodes.citation_auditor import citation_auditor_node

from Nodes.hitl import human_review

# Router imports
from Nodes.remember import remember_node
from Nodes.research_router import research_router
from Nodes.quality_router import quality_router
from Nodes.citation_router import citation_router
from Nodes.approved_router import approval_router
from Nodes.chat import chats


# =====================================
# NODE EXECUTION TIME TRACKER
# =====================================


def track_node(node_name, node_function):

    @wraps(node_function)
    def wrapper(*args, **kwargs):

        print(f"\n[STARTED] {node_name}", flush=True)

        start = time.perf_counter()

        try:
            result = node_function(*args, **kwargs)
            return result

        finally:
            elapsed = time.perf_counter() - start

            print(
                f"[FINISHED] {node_name}: {elapsed:.2f} seconds",
                flush=True
            )

    return wrapper


# =====================================
# BUILD LANGGRAPH WORKFLOW
# =====================================

def build_graph(checkpointer=None,store=None):
    
    builder = StateGraph(ResearchState)


    # =====================================
    # 1. REGISTER NODES
    # =====================================

    builder.add_node(
        "initialize_query",
        track_node("initialize_query", initialize_query)
    )
    builder.add_node(
        "chats",
        track_node("chats",chats)
    )
    
    builder.add_node(
        "query_router_node",
        track_node("query_router_node", query_router_node)
    )

    builder.add_node(
        "direct_answer_node",
        track_node("direct_answer_node", direct_answer_node)
    )

    builder.add_node(
        "coordinator",
        track_node("coordinator", coordinator_node)
    )

    builder.add_node(
        "web_research",
        track_node("web_research", web_research)
    )

    builder.add_node(
        "rag_research",
        track_node("rag_research", rag_research)
    )

    builder.add_node(
        "collect_results",
        track_node("collect_results", result_collector_node)
    )

    builder.add_node(
        "evidence_grader",
        track_node("evidence_grader", evidence_grader_node)
    )

    builder.add_node(
        "synthesize_report",
        track_node("synthesize_report", synthesize_report_node)
    )

    builder.add_node(
        "citation_auditor",
        track_node("citation_auditor", citation_auditor_node)
    )

    builder.add_node(
        "human_review",
        track_node("human_review", human_review)

    )
    builder.add_node(
        "remember_node",
        track_node("remember_node",remember_node)

    )


    # =====================================
    # 2. STARTING POINT
    # =====================================

    builder.add_edge(
        START,
        "initialize_query"
    )
    builder.add_edge(
        "initialize_query",
        "chats"
    )

    # =====================================
    # 3. QUERY CLASSIFICATION
    # =====================================

    builder.add_edge(
        "chats",
        "query_router_node"
    )

    builder.add_conditional_edges(
        "query_router_node",
        route_query,
        {
            "direct_answer_node": "direct_answer_node",
            "coordinator": "coordinator"
        }
    )


    # =====================================
    # 4. SIMPLE QUESTION PATH
    # =====================================

    builder.add_edge(
        "direct_answer_node",
         "remember_node"
    )


    # =====================================
    # 5. COMPLEX RESEARCH PATH
    # =====================================

    # Coordinator -> Web and RAG research
    builder.add_conditional_edges(
        "coordinator",
        research_router,
        ["web_research", "rag_research"]
    )


    # =====================================
    # 6. COLLECT RESEARCH RESULTS
    # =====================================

    builder.add_edge(
        "web_research",
        "collect_results"
    )

    builder.add_edge(
        "rag_research",
        "collect_results"
    )


    # =====================================
    # 7. EVIDENCE GRADING
    # =====================================

    builder.add_edge(
        "collect_results",
        "evidence_grader"
    )

    builder.add_conditional_edges(
        "evidence_grader",
        quality_router,
        {
            "synthesize_report": "synthesize_report",
            "coordinator": "coordinator"
        }
    )


    # =====================================
    # 8. REPORT SYNTHESIS
    # =====================================

    builder.add_edge(
        "synthesize_report",
        "citation_auditor"
    )


    # =====================================
    # 9. CITATION AUDITING
    # =====================================

    builder.add_conditional_edges(
        "citation_auditor",
        citation_router,
        {
            "human_review": "human_review",
            "synthesize_report": "synthesize_report"
        }
    )


    # =====================================
    # 10. HUMAN-IN-THE-LOOP
    # =====================================

    builder.add_conditional_edges(
        "human_review",
        approval_router,
        {
            "remember_node": "remember_node",
            "coordinator": "coordinator"
        }
    )

    builder.add_edge("remember_node",END)


    # =====================================
    # 11. CHECKPOINTING
    # =====================================
    graph = builder.compile(
            checkpointer=checkpointer,
            store=store
        
        )
    
    return graph


    
# Outside build_graph()
if __name__ == "__main__":

    graph = build_graph()

    png_data = graph.get_graph().draw_mermaid_png()

    with open("deep_research_graph.png", "wb") as f:
        f.write(png_data)

    print("Graph generated successfully!")