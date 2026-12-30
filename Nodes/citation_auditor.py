
import os

from typing import Literal
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq

from Nodes.state import ResearchState



load_dotenv()


# ==========================================
# 1. STRUCTURED OUTPUT SCHEMA
# ==========================================

class CitationVerdict(BaseModel):

    status: Literal[
        "SUPPORTED",
        "UNSUPPORTED",
        "UNCERTAIN"
    ] = Field(
        description="Whether the supplied evidence supports the claim."
    )

    explanation: str = Field(
        description="Explain why the evidence supports or fails to support the claim."
    )

    issues: list[str] = Field(
        default_factory=list,
        description="Problems identified with the citation."
    )


# ==========================================
# 2. INITIALIZE LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=1024
)

auditor_llm = llm.with_structured_output(
    CitationVerdict,
    method="json_schema"
)


# ==========================================
# 3. CITATION AUDITOR NODE
# ==========================================

def citation_auditor_node(state: ResearchState):

    print("\n========== CITATION AUDITOR STARTED ==========")

    structured_report = state.get(
        "structured_report", {}
    )

    claims = structured_report.get("claims", [])

    audit_results = []

    # ------------------------------------------
    # STEP 1: VALIDATE REPORT
    # ------------------------------------------

    if not claims:

        return {
            "citation_audit_results": [],
            "citation_valid": False,
            "citation_issues": [
                "No research claims available for auditing."
            ]
        }

    # ------------------------------------------
    # STEP 2: AUDIT EACH CLAIM
    # ------------------------------------------

    for index, item in enumerate(claims, start=1):

        claim = item.get("claim", "")

        sources = item.get("sources", [])

        print(f"\nAuditing claim {index}/{len(claims)}")

        # ----------------------------------
        # STEP 3: CHECK AVAILABLE SOURCES
        # ----------------------------------

        if not sources:

            audit_results.append({

                "claim": claim,

                "supported": False,

                "status": "UNSUPPORTED",

                "explanation": "No supporting sources were attached.",

                "issues": ["Missing supporting sources."],

                "audited_sources": []

            })

            continue

        # ----------------------------------
        # STEP 4: PREPARE SOURCE EVIDENCE
        # ----------------------------------

        verified_sources = []

        source_issues = []

        for source in sources:

            excerpt = source.get(
                "supporting_excerpt", ""
            )

            excerpt_verified = source.get(
                "excerpt_verified", False
            )

            # Reject missing or unverified excerpts.

            if not excerpt.strip():

                source_issues.append(
                    f"Missing excerpt for {source.get('source_id', 'unknown source')}."
                )

                continue

            if not excerpt_verified:

                source_issues.append(
                    f"Excerpt not verified for {source.get('source_id', 'unknown source')}."
                )

                continue

            verified_sources.append({

                "evidence_ref": source.get("evidence_ref"),

                "source_id": source.get("source_id"),

                "source_type": source.get("source_type"),

                "title": source.get("title"),

                "url": source.get("url"),

                "document": source.get("document"),

                "page": source.get("page"),

                "supporting_excerpt": excerpt

            })

        # ----------------------------------
        # STEP 5: CHECK IF USABLE EVIDENCE EXISTS
        # ----------------------------------

        if not verified_sources:

            audit_results.append({

                "claim": claim,

                "supported": False,

                "status": "UNSUPPORTED",

                "explanation": "No verified supporting excerpts are available.",

                "issues": source_issues,

                "audited_sources": []

            })

            continue

        # ----------------------------------
        # STEP 6: CREATE AUDIT PROMPT
        # ----------------------------------

        prompt = f"""
You are an expert Citation Auditor.

Your task is to determine whether the supplied
source excerpts actually support the research claim.

RESEARCH CLAIM:
{claim}

VERIFIED SOURCE EXCERPTS:
{verified_sources}

AUDIT INSTRUCTIONS:

1. Evaluate the actual meaning of each excerpt.
2. Determine whether the excerpts support the claim.
3. Do not rely on source titles or URLs as proof.
4. Do not assume a source supports a claim simply
   because it is relevant to the topic.
5. Do not introduce external knowledge.
6. Identify exaggerations or unsupported details.
7. Consider whether the claim is stronger than
   what the excerpt actually establishes.
8. If evidence is ambiguous or incomplete,
   return UNCERTAIN.
9. If no excerpt supports the claim,
   return UNSUPPORTED.
10. If at least one excerpt adequately supports
    the entire claim, return SUPPORTED.

IMPORTANT:

The excerpts have already passed textual
verification against their original retrieved
source content.

However, textual verification does not guarantee
semantic support.

Return your verdict using the required schema.
"""

        # ----------------------------------
        # STEP 7: INVOKE AUDITOR
        # ----------------------------------

        try:

            response = auditor_llm.invoke(prompt)

            supported = (
                response.status == "SUPPORTED"
            )

            issues = (
                source_issues + response.issues
            )

            audit_results.append({

                "claim": claim,

                "supported": supported,

                "status": response.status,

                "explanation": response.explanation,

                "issues": issues,

                "audited_sources": verified_sources

            })

            print("Status:", response.status)

            print("Explanation:", response.explanation)

        except Exception as e:

            print("Citation audit failed:", str(e))

            audit_results.append({

                "claim": claim,

                "supported": False,

                "status": "UNCERTAIN",

                "explanation": f"Audit execution failed: {str(e)}",

                "issues": ["Citation audit execution error."],

                "audited_sources": verified_sources

            })

    # ------------------------------------------
    # STEP 8: DETERMINE OVERALL CITATION VALIDITY
    # ------------------------------------------

    citation_valid = (

        len(audit_results) == len(claims)

        and len(audit_results) > 0

        and all(
            item["status"] == "SUPPORTED"
            for item in audit_results
        )

    )

    # ------------------------------------------
    # STEP 9: COLLECT CITATION ISSUES
    # ------------------------------------------

    citation_issues = []

    for result in audit_results:

        if result["status"] != "SUPPORTED":

            citation_issues.append({

                "claim": result["claim"],

                "status": result["status"],

                "explanation": result["explanation"],

                "issues": result["issues"]

            })

    # ------------------------------------------
    # STEP 10: PRINT RESULTS
    # ------------------------------------------

    print("\n========== CITATION AUDIT RESULTS ==========")

    print("Total claims:", len(claims))

    print(
        "Supported claims:",
        sum(
            item["status"] == "SUPPORTED"
            for item in audit_results
        )
    )

    print(
        "Unsupported claims:",
        sum(
            item["status"] == "UNSUPPORTED"
            for item in audit_results
        )
    )

    print(
        "Uncertain claims:",
        sum(
            item["status"] == "UNCERTAIN"
            for item in audit_results
        )
    )

    print("Citation valid:", citation_valid)

    # ------------------------------------------
    # STEP 11: RETURN LANGGRAPH STATE
    # ------------------------------------------

    return {

        "citation_audit_results": audit_results,

        "citation_valid": citation_valid,

        "citation_issues": citation_issues

    }
