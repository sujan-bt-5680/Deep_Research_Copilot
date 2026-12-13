from Nodes.state import ResearchState


def quality_router(state: ResearchState):

    score = state.get("evidence_score", 0)
    sufficient = state.get("research_sufficient", False)
    retry_count = state.get("retry_count", 0)

    MAX_RETRIES = 1
    MINIMUM_SCORE = 80

    print("\n========== QUALITY ROUTER ==========")

    print("Evidence score:", score)
    print("Research sufficient:", sufficient)
    print("Retry count:", retry_count)

    # Condition 1: Research is good enough
    if sufficient and score >= MINIMUM_SCORE:

        print("Decision: Research is sufficient")
        return "synthesize_report"

    # Condition 2: Research is insufficient, but retries remain
    if retry_count < MAX_RETRIES:

        print("Decision: More research required")
        return "coordinator"

    # Condition 3: Maximum retries reached
    print("Decision: Maximum retries reached")
    print("Proceeding with available evidence and gaps disclosed.")

    return "synthesize_report"

























