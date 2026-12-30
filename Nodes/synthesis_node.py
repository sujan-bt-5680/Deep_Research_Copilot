
import json
import logging

from pydantic import BaseModel, Field, ConfigDict
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage


logger = logging.getLogger(__name__)


# ==========================================
# 1. PYDANTIC OUTPUT SCHEMAS
# ==========================================

class SynthesisClaim(BaseModel):

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(
        description="One concise factual research claim."
    )

    evidence_refs: list[str] = Field(
        description="IDs of supplied evidence records supporting this claim. Use only provided IDs."
    )


class SynthesisDraft(BaseModel):

    model_config = ConfigDict(extra="forbid")

    title: str

    summary: str

    claims: list[SynthesisClaim]


class SourceReference(BaseModel):

    model_config = ConfigDict(extra="forbid")

    evidence_ref: str

    source_id: str

    source_type: str

    title: str

    url: str | None = None

    document: str | None = None

    page: int | None = None

    chunk_id: str | None = None

    supporting_excerpt: str

    excerpt_verified: bool


class ResearchClaim(BaseModel):

    model_config = ConfigDict(extra="forbid")

    claim: str

    sources: list[SourceReference] = Field(
        default_factory=list
    )


class ResearchReport(BaseModel):

    model_config = ConfigDict(extra="forbid")

    title: str

    summary: str

    claims: list[ResearchClaim]


# ==========================================
# 2. GROQ LLM CONFIGURATION
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=1500
)

synthesizer_llm = llm.with_structured_output(
    SynthesisDraft,
    method="json_schema",
    strict=True
)


# ==========================================
# 3. PREPARE EVIDENCE
# ==========================================

def prepare_evidence_for_synthesis(evidence):

    formatted_evidence = []

    evidence_registry = {}

    for item_index, item in enumerate(evidence):

        if item.get("status") == "failed":
            continue

        findings = item.get("findings", "")

        # Skip empty findings.
        if not findings.strip():
            continue

        compact_evidence = {

            "agent": item.get("agent", ""),

            "task": item.get("task", ""),

            "findings": findings[:1000],

            "source_evidence": []

        }

        # Process claim-to-source mappings.

        for source_index, source in enumerate(
            item.get("source_evidence", [])
        ):

            evidence_ref = (
                f"E{item_index + 1}_{source_index + 1}"
            )

            evidence_registry[evidence_ref] = source

            compact_evidence["source_evidence"].append({

                "evidence_ref": evidence_ref,

                "claim_title": source.get("claim_title", ""),

                "claim": source.get("claim", "")[:400],

                "source_id": source.get("source_id", ""),

                "source_type": source.get("source_type", ""),

                "title": source.get("title", ""),

                "url": source.get("url"),

                "document": source.get("document"),

                "page": source.get("page"),

                "supporting_excerpt": source.get(
                    "supporting_excerpt", ""
                )[:400],

                "excerpt_verified": source.get(
                    "excerpt_verified", False
                )

            })

        formatted_evidence.append(compact_evidence)

    return formatted_evidence, evidence_registry


# ==========================================
# 4. SYNTHESIS NODE
# ==========================================

def synthesize_report_node(state):

    logger.info("Starting research report synthesis...")

    question = state.get("question", "")

    evidence = state.get("evidence", [])

    if not question:
        raise ValueError("Research question is missing.")

    if not evidence:
        raise ValueError("No research evidence available.")

    # --------------------------------------
    # STEP 1: PREPARE EVIDENCE
    # --------------------------------------

    formatted_evidence, evidence_registry = (
        prepare_evidence_for_synthesis(evidence)
    )

    if not formatted_evidence:
        raise ValueError("No usable research findings available.")

    evidence_context = json.dumps(
        formatted_evidence,
        ensure_ascii=False,
        default=str
    )

    # --------------------------------------
    # STEP 2: BUILD PROMPT
    # --------------------------------------

    prompt = f"""
You are an expert research report synthesizer.

ORIGINAL RESEARCH QUESTION:
{question}

COLLECTED RESEARCH EVIDENCE:
{evidence_context}

INSTRUCTIONS:

1. Create a concise research report title.
2. Write an executive summary.
3. Extract between 1 and 6 important factual claims.
4. Combine overlapping findings where appropriate.
5. Use only the supplied research evidence.
6. Never invent facts.
7. Every factual claim should use relevant evidence_refs.
8. Select evidence_refs ONLY from the supplied records.
9. Do not create source IDs, URLs or evidence references.
10. Do not attach unrelated sources to claims.
11. Do not use unverified excerpts as if they were verified.
12. If a claim has no supporting evidence, return an empty
    evidence_refs list.
13. Do not invent a source to fill missing evidence.

IMPORTANT:

The evidence_refs are identifiers created by the application.

You must return those identifiers exactly as provided.

Return structured output only.
"""

    # --------------------------------------
    # STEP 3: DEBUG INFORMATION
    # --------------------------------------

    print("\n========== SYNTHESIS DEBUG ==========")

    print("Question characters:", len(question))

    print("Original evidence items:", len(evidence))

    print("Prepared evidence items:", len(formatted_evidence))

    print("Available evidence references:", len(evidence_registry))

    print("Evidence context characters:", len(evidence_context))

    # --------------------------------------
    # STEP 4: GENERATE STRUCTURED REPORT
    # --------------------------------------

    structured_draft = synthesizer_llm.invoke(prompt)

    if not isinstance(structured_draft, SynthesisDraft):

        structured_draft = SynthesisDraft.model_validate(
            structured_draft
        )

    # --------------------------------------
    # STEP 5: VALIDATE CLAIM COUNT
    # --------------------------------------

    if not 1 <= len(structured_draft.claims) <= 6:

        raise ValueError(
            "Research report must contain between 1 and 6 claims."
        )

    # --------------------------------------
    # STEP 6: RESOLVE EVIDENCE REFERENCES
    # --------------------------------------

    final_claims = []

    for claim in structured_draft.claims:

        resolved_sources = []

        for evidence_ref in claim.evidence_refs:

            source = evidence_registry.get(evidence_ref)

            if source is None:

                logger.warning(
                    "Invalid evidence reference: %s",
                    evidence_ref
                )

                continue

            resolved_sources.append({

                "evidence_ref": evidence_ref,

                "source_id": source.get("source_id", ""),

                "source_type": source.get("source_type", ""),

                "title": source.get("title", ""),

                "url": source.get("url"),

                "document": source.get("document"),

                "page": source.get("page"),

                "chunk_id": source.get("chunk_id"),

                "supporting_excerpt": source.get(
                    "supporting_excerpt", ""
                ),

                "excerpt_verified": source.get(
                    "excerpt_verified", False
                )

            })

        final_claims.append({

            "claim": claim.claim,

            "sources": resolved_sources

        })

    # --------------------------------------
    # STEP 7: BUILD FINAL REPORT
    # --------------------------------------

    final_report = ResearchReport(

        title=structured_draft.title,

        summary=structured_draft.summary,

        claims=final_claims

    )

    # --------------------------------------
    # STEP 8: CONVERT TO MARKDOWN
    # --------------------------------------

    markdown_report = (
        f"# {final_report.title}\n\n"
    )

    markdown_report += (
        f"## Executive Summary\n\n"
        f"{final_report.summary}\n\n"
    )

    markdown_report += "## Key Findings\n\n"

    for index, claim in enumerate(
        final_report.claims,
        start=1
    ):

        markdown_report += (
            f"### {index}. {claim.claim}\n\n"
        )

        if claim.sources:

            markdown_report += "**Sources:**\n\n"

            for source in claim.sources:

                source_text = f"- {source.title}"

                if source.url:
                    source_text += f" — {source.url}"

                if source.document:
                    source_text += (
                        f" (Document: {source.document})"
                    )

                if source.page is not None:
                    source_text += (
                        f" (Page: {source.page})"
                    )

                markdown_report += source_text + "\n"

            markdown_report += "\n"

        else:

            markdown_report += (
                "*No supporting source was attached.*\n\n"
            )

    # --------------------------------------
    # STEP 9: COLLECT CITATION SOURCES
    # --------------------------------------

    citation_sources = []

    seen_refs = set()

    for claim in final_report.claims:

        for source in claim.sources:

            if source.evidence_ref in seen_refs:
                continue

            seen_refs.add(source.evidence_ref)

            citation_sources.append(
                source.model_dump()
            )

    # --------------------------------------
    # STEP 10: CREATE AI MESSAGE
    # --------------------------------------

    synthesis_message = AIMessage(

        content=(
            "Research Report Synthesis Completed.\n\n"

            f"Report Title: {final_report.title}\n\n"

            f"Executive Summary:\n"
            f"{final_report.summary}\n\n"

            "Final Research Report:\n\n"

            f"{markdown_report}\n\n"

            f"Total Research Claims: {len(final_report.claims)}\n"

            f"Total Citation Sources: {len(citation_sources)}"
        )

    )

    # --------------------------------------
    # STEP 11: RETURN LANGGRAPH STATE
    # --------------------------------------

    print("\n========== SYNTHESIS COMPLETED ==========")

    print("Final claims:", len(final_report.claims))

    print("Citation sources:", len(citation_sources))

    print("Markdown length:", len(markdown_report))

    logger.info("Research report synthesis completed.")

    return {

        "final_report": markdown_report,

        "structured_report": final_report.model_dump(),

        "citation_sources": citation_sources,

        "messages": [
            synthesis_message
        ]

    }
