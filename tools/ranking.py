"""Source ranking and deduplication for retrieved candidates."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse


HIGH_QUALITY_DOMAINS = {
    "arxiv.org",
    "nature.com",
    "science.org",
    "acm.org",
    "ieee.org",
    "nih.gov",
    "who.int",
    "stanford.edu",
    "mit.edu",
    "ox.ac.uk",
    "cam.ac.uk",
    "openai.com",
    "deepmind.com",
    "anthropic.com",
    "huggingface.co",
    "wikipedia.org",
    "gov",
    "edu",
}


def _domain(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
        return host.lower().lstrip("www.")
    except Exception:
        return ""


def _quality_score(url: str, title: str, content: str) -> float:
    domain = _domain(url)
    score = 0.35
    for hq in HIGH_QUALITY_DOMAINS:
        if domain.endswith(hq) or hq in domain:
            score = 0.9
            break
    if content and len(content) > 1500:
        score = min(1.0, score + 0.05)
    if title and len(title.split()) >= 4:
        score = min(1.0, score + 0.05)
    return round(score, 3)


def _relevance_score(question: str, title: str, snippet: str, content: str) -> float:
    q_tokens = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) > 2}
    if not q_tokens:
        return 0.4
    blob = f"{title} {snippet} {content[:2000]}".lower()
    hits = sum(1 for t in q_tokens if t in blob)
    return round(min(1.0, hits / max(3, len(q_tokens))), 3)


def _recency_score(published: str | None) -> float:
    if not published or published.lower() in {"unknown", "n/a", ""}:
        return 0.45
    year_match = re.search(r"(20\d{2})", published)
    if not year_match:
        return 0.45
    year = int(year_match.group(1))
    if year >= 2024:
        return 1.0
    if year >= 2022:
        return 0.8
    if year >= 2019:
        return 0.6
    return 0.35


def _content_length_score(content: str) -> float:
    n = len(content or "")
    if n >= 3000:
        return 1.0
    if n >= 1500:
        return 0.8
    if n >= 600:
        return 0.55
    if n >= 150:
        return 0.35
    return 0.1


def score_source(question: str, source: Dict[str, Any]) -> Dict[str, float]:
    relevance = _relevance_score(
        question,
        source.get("title", ""),
        source.get("snippet", ""),
        source.get("content", ""),
    )
    quality = _quality_score(
        source.get("url", ""),
        source.get("title", ""),
        source.get("content", ""),
    )
    recency = _recency_score(source.get("published"))
    content_length = _content_length_score(source.get("content", ""))
    total = round(
        0.4 * relevance + 0.25 * quality + 0.15 * recency + 0.2 * content_length, 3
    )
    return {
        "relevance": relevance,
        "quality": quality,
        "recency": recency,
        "content_length": content_length,
        "total": total,
    }


def rank_and_dedupe_sources(
    question: str,
    sources: List[Dict[str, Any]],
    max_keep: int = 6,
) -> List[Dict[str, Any]]:
    """Score, dedupe near-identical URLs/titles, and keep the top sources."""
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    scored: List[Tuple[float, Dict[str, Any]]] = []

    for src in sources:
        url = (src.get("url") or "").rstrip("/").lower()
        title_key = re.sub(r"\s+", " ", (src.get("title") or "").lower()).strip()
        if not url or url in seen_urls:
            continue
        if title_key and title_key in seen_titles:
            continue
        seen_urls.add(url)
        if title_key:
            seen_titles.add(title_key)

        scores = score_source(question, src)
        enriched = dict(src)
        enriched["relevance_score"] = scores["relevance"]
        enriched["quality_score"] = scores["quality"]
        enriched["rank_score"] = scores["total"]
        scored.append((scores["total"], enriched))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:max_keep]]
