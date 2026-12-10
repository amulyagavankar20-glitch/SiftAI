from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from tools.extraction import get_evidence_ledger


@tool("evaluate_answer")
def evaluate_answer(
    draft_summary: str,
    sub_questions_covered: List[str],
) -> Dict[str, Any]:
    """Check whether the evidence ledger supports a complete cited answer."""
    ledger = get_evidence_ledger()
    missing: List[str] = []
    unsupported: List[str] = []

    verified = [r for r in ledger if getattr(r, "verified", False)]
    sources = {record.source_url for record in ledger if record.source_url}

    if len(ledger) < 2:
        missing.append("At least two distinct source-backed claims are required before finalizing.")
    if len(verified) < 1:
        missing.append("At least one claim must pass quote-in-source verification.")
    if len(sources) < 2 and len(ledger) >= 2:
        missing.append("Evidence should come from multiple distinct sources for reliability.")
    if not sub_questions_covered:
        missing.append("At least one sub-question must be marked as covered.")
    if not draft_summary or not draft_summary.strip():
        unsupported.append("Draft summary is empty. Provide an evidence-backed summary.")

    for record in ledger:
        if not getattr(record, "verified", False):
            unsupported.append(
                f"Unverified claim: {record.claim[:120]} ({getattr(record, 'verification_note', 'no note')})"
            )

    total = len(ledger)
    supported_count = len(verified)
    precision = round(supported_count / total, 3) if total else 0.0

    verdict = "pass" if (not missing and supported_count >= 1 and precision >= 0.5) else "revise"

    return {
        "verdict": verdict,
        "missing_evidence": missing,
        "unsupported_claims": unsupported[:12],
        "covered_sub_questions": sub_questions_covered,
        "total_evidence_claims": total,
        "supported_claims": supported_count,
        "total_sources": len(sources),
        "citation_precision": precision,
    }


@tool("finalize_report")
def finalize_report(
    synthesis: str,
    comparison_table_markdown: Optional[str] = "",
    limitations_analysis: Optional[str] = "",
) -> str:
    """Assemble a cited report from the current evidence ledger."""
    ledger = get_evidence_ledger()
    evidence: List[str] = []
    sources: List[str] = []
    verified_count = 0

    for index, record in enumerate(ledger, 1):
        verified = getattr(record, "verified", False)
        if verified:
            verified_count += 1
        badge = "verified" if verified else "unverified"
        evidence.append(
            f"[{index}] **Claim:** {record.claim}\n"
            f"    - **Quote:** \"{record.quote}\"\n"
            f"    - **Status:** {badge} | **Confidence:** {record.confidence}\n"
            f"    - **Methodology:** {record.methodology} | "
            f"**Dataset:** {record.sample_size_or_dataset}\n"
            f"    - **Limitations:** {record.limitations}\n"
            f"    - **Source:** {record.source_url} ({record.publication_date})"
        )
        if record.source_url and record.source_url not in sources:
            sources.append(record.source_url)

    sections = [
        "# Research Report\n",
        f"## Executive Synthesis\n{synthesis}\n",
    ]

    comp = (comparison_table_markdown or "").strip()
    if comp and comp.lower() not in {"n/a", "none"}:
        sections.append(f"## Key Findings & Comparative Analysis\n{comp}\n")

    limitations = (limitations_analysis or "").strip()
    if limitations and limitations.lower() not in {"n/a", "none"}:
        sections.append(f"## Limitations & Uncertainty\n{limitations}\n")

    ledger_content = "\n\n".join(evidence) if evidence else "No verified evidence recorded."
    sections.append(
        f"## Evidence Ledger ({verified_count}/{len(ledger)} verified)\n{ledger_content}\n"
    )

    ref_content = "\n".join(f"- {url}" for url in sources) if sources else "- None"
    sections.append(f"## Primary References\n{ref_content}")

    return "\n".join(sections)
