"""Lightweight contradiction detection across extracted claims."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


NEGATION_PAIRS = [
    ("increase", "decrease"),
    ("improves", "worsens"),
    ("better", "worse"),
    ("higher", "lower"),
    ("outperforms", "underperforms"),
    ("effective", "ineffective"),
    ("supports", "refutes"),
    ("superior", "inferior"),
    ("positive", "negative"),
    ("success", "failure"),
    ("safe", "unsafe"),
    ("true", "false"),
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", _normalize(text)) if len(t) > 2}


def _opposing(a: str, b: str) -> bool:
    na, nb = _normalize(a), _normalize(b)
    for pos, neg in NEGATION_PAIRS:
        if (pos in na and neg in nb) or (neg in na and pos in nb):
            return True
    # explicit negation patterns
    if (" not " in na and " not " not in nb) or (" not " in nb and " not " not in na):
        overlap = _tokens(a) & _tokens(b)
        if len(overlap) >= 3:
            return True
    return False


def detect_contradictions(claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return pairs of claims that appear to conflict."""
    findings: List[Dict[str, Any]] = []
    for i, left in enumerate(claims):
        for right in claims[i + 1 :]:
            l_claim = left.get("claim", "")
            r_claim = right.get("claim", "")
            if not l_claim or not r_claim:
                continue
            overlap = _tokens(l_claim) & _tokens(r_claim)
            if len(overlap) < 2:
                continue
            if _opposing(l_claim, r_claim):
                findings.append(
                    {
                        "claim_a": l_claim,
                        "claim_b": r_claim,
                        "source_a": left.get("source_url") or left.get("source_id"),
                        "source_b": right.get("source_url") or right.get("source_id"),
                        "reason": "opposing polarity on overlapping topic",
                    }
                )
    return findings


def contradiction_summary(claims: List[Dict[str, Any]]) -> Dict[str, Any]:
    pairs = detect_contradictions(claims)
    return {
        "count": len(pairs),
        "items": pairs[:10],
        "messages": [
            f"Possible contradiction: '{p['claim_a'][:120]}' vs '{p['claim_b'][:120]}'"
            for p in pairs[:5]
        ],
    }
