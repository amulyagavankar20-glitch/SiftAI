import contextvars
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool
from pydantic import ValidationError

from schemas.evidence import ClaimRecord

GLOBAL_EVIDENCE_LEDGER: List[ClaimRecord] = []
_current_ledger: contextvars.ContextVar[Optional[List[ClaimRecord]]] = contextvars.ContextVar(
    "evidence_ledger", default=None
)


def get_evidence_ledger() -> List[ClaimRecord]:
    ledger = _current_ledger.get()
    if ledger is not None:
        return ledger
    return GLOBAL_EVIDENCE_LEDGER


def set_job_evidence_ledger(ledger: Optional[List[ClaimRecord]] = None) -> List[ClaimRecord]:
    if ledger is None:
        ledger = []
    _current_ledger.set(ledger)
    return ledger


def clear_evidence_ledger() -> None:
    ledger = _current_ledger.get()
    if ledger is not None:
        ledger.clear()
    GLOBAL_EVIDENCE_LEDGER.clear()


def evidence_snapshot() -> List[Dict[str, Any]]:
    return [record.model_dump() for record in get_evidence_ledger()]


@tool("extract_claims")
def extract_claims(claims: Any) -> Dict[str, Any]:
    """Record source-backed claims in the evidence ledger."""
    if isinstance(claims, dict):
        claims = [claims]
    elif not isinstance(claims, list):
        return {"status": "error", "error": "Claims input must be a list of claim dictionaries."}

    ledger = get_evidence_ledger()
    added: List[ClaimRecord] = []
    errors: List[str] = []

    for item in claims:
        if not isinstance(item, dict):
            errors.append(f"Invalid claim item: {item}")
            continue

        item_copy = dict(item)
        if "source_url" not in item_copy and "url" in item_copy:
            item_copy["source_url"] = item_copy["url"]
        if "quote" not in item_copy:
            item_copy["quote"] = item_copy.get("snippet") or item_copy.get("claim", "")
        if "claim" not in item_copy:
            item_copy["claim"] = item_copy.get("quote", "Unspecified claim")

        conf = str(item_copy.get("confidence", "medium")).lower()
        item_copy["confidence"] = conf if conf in ("high", "medium", "low") else "medium"

        try:
            record = ClaimRecord.model_validate(item_copy)
        except ValidationError as exc:
            errors.append(f"Invalid claim record: {exc}")
            continue

        ledger.append(record)
        added.append(record)

    if not added and errors:
        return {"status": "error", "error": "; ".join(errors)}

    return {
        "status": "success",
        "added_claims": len(added),
        "total_ledger_entries": len(ledger),
        "recorded_claims": [
            {
                "claim": record.claim,
                "source_url": record.source_url,
                "confidence": record.confidence,
            }
            for record in added
        ],
    }


@tool("check_contradictions")
def check_contradictions() -> Dict[str, Any]:
    """Group collected claims by methodology for contradiction review."""
    ledger = get_evidence_ledger()
    if not ledger:
        return {"status": "empty", "message": "No claims in evidence ledger."}
    grouped: Dict[str, int] = {}
    for record in ledger:
        methodology = record.methodology or "General"
        grouped[methodology] = grouped.get(methodology, 0) + 1
    return {"ledger_size": len(ledger), "evidence_by_methodology": grouped}
