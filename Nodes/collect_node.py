
from Nodes.state import ResearchState


def result_collector_node(state: ResearchState) -> dict:

    evidence = []

    # ----------------------------------
    # STEP 1: COLLECT WEB RESEARCH
    # ----------------------------------

    for result in state.get("web_results", []):

        evidence.append({

            "agent": "web_research",

            "task": result.get("task", ""),

            "findings": result.get("research", ""),

            # Original Tavily sources
            "sources": result.get("sources", []),

            # Claim-to-source mapping
            "source_evidence": result.get("source_evidence", []),

            "status": result.get("status", "success")

        })

    # ----------------------------------
    # STEP 2: COLLECT RAG RESEARCH
    # ----------------------------------

    for result in state.get("rag_results", []):

        evidence.append({

            "agent": "rag_research",

            "task": result.get("task", ""),

            "findings": result.get("research", ""),

            # Original retrieved documents
            "sources": result.get("sources", []),

            # Claim-to-source mapping
            "source_evidence": result.get("source_evidence", []),

            "status": result.get("status", "success")

        })

    # ----------------------------------
    # STEP 3: LOG RESULTS
    # ----------------------------------

    print("\n========== RESULT COLLECTOR ==========")

    print(
        "Web results:",
        len(state.get("web_results", []))
    )

    print(
        "RAG results:",
        len(state.get("rag_results", []))
    )

    print(
        "Total evidence items:",
        len(evidence)
    )

    total_sources = sum(
        len(item["sources"])
        for item in evidence
    )

    total_claim_evidence = sum(
        len(item["source_evidence"])
        for item in evidence
    )

    print("Total original sources:", total_sources)

    print("Total claim-source mappings:", total_claim_evidence)

    # ----------------------------------
    # STEP 4: RETURN UPDATED STATE
    # ----------------------------------

    return {
        "evidence": evidence
    }
