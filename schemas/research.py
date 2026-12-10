from datetime import datetime
from typing import Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


ResearchStatus = Literal[
    "queued",
    "planning",
    "searching",
    "fetching",
    "extracting",
    "verifying",
    "synthesizing",
    "completed",
    "failed",
    "cancelled",
]


class SourceRecord(BaseModel):
    id: str
    title: str
    url: str
    snippet: str = ""
    content: str = ""
    published: Optional[str] = None
    source_type: Literal["web", "pdf", "api"] = "web"
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    rank_score: float = Field(default=0.0, ge=0.0, le=1.0)
    fetched: bool = False
    error: Optional[str] = None


class CitationRecord(BaseModel):
    id: str
    source_id: str
    claim: str
    quote: str
    confidence: Literal["high", "medium", "low"] = "medium"
    verified: bool = False
    support_score: float = Field(default=0.0, ge=0.0, le=1.0)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class ResearchState(TypedDict, total=False):
    job_id: str
    question: str
    model: str
    status: ResearchStatus
    sub_questions: List[str]
    search_queries: List[str]
    sources: List[dict]
    claims: List[dict]
    citations: List[dict]
    missing_evidence: List[str]
    contradictions: List[str]
    answer: str
    error: Optional[str]
    iteration: int
    max_iterations: int
    followup_rounds: int
    max_followups: int
    token_usage: dict
    started_at: datetime
    updated_at: datetime
    cancelled: bool


def new_research_state(
    job_id: str,
    question: str,
    model: str,
    max_iterations: int,
    max_followups: int = 2,
) -> ResearchState:
    now = datetime.now()
    return {
        "job_id": job_id,
        "question": question,
        "model": model,
        "status": "queued",
        "sub_questions": [],
        "search_queries": [],
        "sources": [],
        "claims": [],
        "citations": [],
        "missing_evidence": [],
        "contradictions": [],
        "answer": "",
        "error": None,
        "iteration": 0,
        "max_iterations": max_iterations,
        "followup_rounds": 0,
        "max_followups": max_followups,
        "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "started_at": now,
        "updated_at": now,
        "cancelled": False,
    }


def state_snapshot(state: ResearchState) -> Dict[str, object]:
    return {
        "job_id": state.get("job_id"),
        "question": state.get("question"),
        "status": state.get("status"),
        "sub_questions": state.get("sub_questions", []),
        "search_queries": state.get("search_queries", []),
        "sources": state.get("sources", []),
        "claims": state.get("claims", []),
        "citations": state.get("citations", []),
        "missing_evidence": state.get("missing_evidence", []),
        "contradictions": state.get("contradictions", []),
        "answer": state.get("answer", ""),
        "error": state.get("error"),
        "iteration": state.get("iteration", 0),
        "max_iterations": state.get("max_iterations", 0),
        "followup_rounds": state.get("followup_rounds", 0),
        "token_usage": state.get("token_usage", {}),
        "cancelled": state.get("cancelled", False),
    }
