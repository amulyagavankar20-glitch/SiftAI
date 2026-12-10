"""Evidence ledger + claim extraction and quote-in-source verification."""
from __future__ import annotations

import contextvars
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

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


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def quote_supported_in_source(quote: str, source_text: str, min_len: int = 20) -> Tuple[bool, float, str]:
    """Check whether an exact (or near-exact) quote appears in the source text.

    Returns (supported, support_score, note).
    """
    q = _normalize_space(quote)
    s = _normalize_space(source_text)
    if len(q) < min_len:
        return False, 0.0, "quote too short to verify"
    if not s:
        return False, 0.0, "empty source content"

    q_lower = q.lower()
    s_lower = s.lower()
    if q_lower in s_lower:
        return True, 1.0, "exact quote match"

    # Allow minor whitespace / punctuation drift by checking long contiguous spans.
    span = min(80, max(30, len(q) // 2))
    windows = [q_lower[i : i + span] for i in range(0, max(1, len(q_lower) - span + 1), max(1, span // 2))]
    hits = sum(1 for w in windows if w and w in s_lower)
    if windows and hits / len(windows) >= 0.6:
        score = round(hits / len(windows), 3)
        return True, score, "near-exact quote span match"

    # Token overlap fallback (stricter than the old code).
    q_tokens = [t for t in re.findall(r"[a-z0-9]+", q_lower) if len(t) > 2]
    if len(q_tokens) < 5:
        return False, 0.0, "quote not found in source"
    s_token_set = set(re.findall(r"[a-z0-9]+", s_lower))
    overlap = sum(1 for t in q_tokens if t in s_token_set) / len(q_tokens)
    if overlap >= 0.85:
        return True, round(overlap, 3), "high token overlap with source"
    return False, round(overlap, 3), "quote not found in source"


def verify_claim_against_sources(
    claim: Dict[str, Any],
    sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Attach verification status to a claim dict."""
    quote = claim.get("quote") or ""
    source_id = claim.get("source_id")
    source_url = claim.get("source_url")

    source_map = {s.get("id"): s for s in sources}
    source = None
    if source_id and source_id in source_map:
        source = source_map[source_id]
    elif source_url:
        source = next((s for s in sources if s.get("url") == source_url), None)

    if source is None:
        claim["verified"] = False
        claim["support_score"] = 0.0
        claim["verification_note"] = "source not found"
        return claim

    content = (source.get("content") or "") + " " + (source.get("snippet") or "")
    supported, score, note = quote_supported_in_source(quote, content)
    claim["verified"] = supported
    claim["support_score"] = score
    claim["verification_note"] = note
    claim["source_id"] = source.get("id") or claim.get("source_id")
    claim["source_url"] = source.get("url") or claim.get("source_url")
    return claim


def extract_claims_from_source(
    source: Dict[str, Any],
    question: str,
    max_claims: int = 3,
) -> List[Dict[str, Any]]:
    """Deterministic claim extraction from a source without requiring an LLM.

    Splits content into candidate sentences, keeps those that overlap the
    question and have enough substance, and records the sentence as the quote.
    """
    content = _normalize_space(source.get("content") or source.get("snippet") or "")
    if len(content) < 40:
        return []

    # Sentence-ish split
    parts = re.split(r"(?<=[.!?])\s+", content)
    q_tokens = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) > 2}
    candidates: List[Tuple[float, str]] = []
    for part in parts:
        sentence = _normalize_space(part)
        if len(sentence) < 40 or len(sentence) > 350:
            continue
        s_tokens = {t for t in re.findall(r"[a-z0-9]+", sentence.lower()) if len(t) > 2}
        if not s_tokens:
            continue
        overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
        # Prefer informative sentences with some question overlap.
        if overlap >= 0.15 or len(s_tokens) >= 12:
            score = overlap + min(0.3, len(s_tokens) / 40)
            candidates.append((score, sentence))

    candidates.sort(key=lambda x: x[0], reverse=True)
    claims: List[Dict[str, Any]] = []
    for _, sentence in candidates[:max_claims]:
        claims.append(
            {
                "id": f"clm-{uuid.uuid4().hex[:8]}",
                "claim": sentence,
                "quote": sentence,
                "source_url": source.get("url", ""),
                "source_id": source.get("id"),
                "publication_date": source.get("published") or "Unknown",
                "methodology": "Extracted from source text",
                "sample_size_or_dataset": "Not reported",
                "limitations": "Automated sentence extraction; inspect the source for context.",
                "confidence": "medium",
                "verified": False,
            }
        )
    return claims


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
        if "id" not in item_copy:
            item_copy["id"] = f"clm-{uuid.uuid4().hex[:8]}"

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
                "id": record.id,
                "claim": record.claim,
                "source_url": record.source_url,
                "confidence": record.confidence,
                "verified": record.verified,
            }
            for record in added
        ],
    }


@tool("check_contradictions")
def check_contradictions() -> Dict[str, Any]:
    """Detect possible contradictions across the evidence ledger."""
    from tools.contradictions import contradiction_summary

    ledger = get_evidence_ledger()
    if not ledger:
        return {"status": "empty", "message": "No claims in evidence ledger.", "count": 0, "messages": []}

    payload = [record.model_dump() for record in ledger]
    summary = contradiction_summary(payload)
    return {
        "status": "ok",
        "ledger_size": len(ledger),
        "count": summary["count"],
        "messages": summary["messages"],
        "items": summary["items"],
    }
