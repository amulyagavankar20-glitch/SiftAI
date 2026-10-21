from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from tools.extraction import GLOBAL_EVIDENCE_LEDGER, get_evidence_ledger


@tool("evaluate_answer")
def evaluate_answer(
    draft_summary: str,
    sub_questions_covered: List[str],
) -> Dict[str, Any]:
    """Check whether the evidence ledger supports a complete cited answer."""
    ledger = get_evidence_ledger()
    missing: List[str] = []
    unsupported: List[str] = []

    if len(ledger) < 2:
        missing.append("At least two distinct source-backed claims are required before finalizing.")

    sources = {record.source_url for record in ledger if record.source_url}
    if len(sources) < 2 and len(ledger) >= 2:
        missing.append("Evidence should come from multiple distinct sources for reliability.")

    if not sub_questions_covered:
        missing.append("At least one sub-question must be marked as covered.")

    if not draft_summary or not draft_summary.strip():
        unsupported.append("Draft summary is empty. Provide an evidence-backed summary.")

    verdict = "pass" if (not missing and not unsupported) else "revise"

    return {
        "verdict": verdict,
        "missing_evidence": missing,
        "unsupported_claims": unsupported,
        "covered_sub_questions": sub_questions_covered,
        "total_evidence_claims": len(ledger),
        "total_sources": len(sources),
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

    for index, record in enumerate(ledger, 1):
        evidence.append(
            f"[{index}] **Claim:** {record.claim}\n"
            f"    - **Quote:** \"{record.quote}\"\n"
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
    if comp and comp.lower() != "n/a" and comp.lower() != "none":
        sections.append(f"## Key Findings & Comparative Analysis\n{comp}\n")

    limitations = (limitations_analysis or "").strip()
    if limitations and limitations.lower() != "n/a" and limitations.lower() != "none":
        sections.append(f"## Limitations & Uncertainty\n{limitations}\n")

    ledger_content = "\n\n".join(evidence) if evidence else "No verified evidence recorded."
    sections.append(f"## Verified Evidence Ledger\n{ledger_content}\n")

    ref_content = "\n".join(f"- {url}" for url in sources) if sources else "- None"
    sections.append(f"## Primary References\n{ref_content}")

    return "\n".join(sections)
