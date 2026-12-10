import hmac
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
from . import job_store
from .research_graph import run_research_graph
from tools.extraction import evidence_snapshot, set_job_evidence_ledger

load_dotenv()

DEFAULT_GROQ_MODEL = config.DEFAULT_GROQ_MODEL
RATE_LIMIT_SAFE_MAX_ITERATIONS = 6


class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    model: Optional[str] = Field(default=None, min_length=1)
    max_iterations: int = Field(default=6, ge=3, le=10)


class ResearchJob(BaseModel):
    id: str
    question: str
    model: Optional[str] = None
    max_iterations: int = 6
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    created_at: str
    updated_at: str
    events: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    report: Optional[str] = None
    error: Optional[str] = None
    token_usage: Dict[str, int] = Field(default_factory=dict)


app = FastAPI(title="SiftAI Evidence-First Research API", version="1.1.0")
logger = logging.getLogger(__name__)
if config.cors_origins():
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

_dashboard = Path(__file__).parent.parent / "dashboard" / "index.html"
_cancel_flags: Dict[str, bool] = {}
_cancel_lock = threading.Lock()


class JobCancelled(Exception):
    """Stops graph execution after a running job is cancelled."""


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = config.api_key()
    if expected and (not x_api_key or not hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


_hits: Dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_limit(request: Request) -> None:
    limit = config.rate_limit_per_minute()
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _hits_lock:
        window = _hits[client_ip]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= limit:
            raise HTTPException(status_code=429, detail="Too many requests. Slow down.")
        window.append(now)


def _is_simple_question(question: str) -> bool:
    words = question.split()
    lower_question = question.lower()
    complex_markers = (
        "compare",
        "comparison",
        "literature review",
        "systematic review",
        "analyze",
        "analysis",
        "evaluate",
        "trade-off",
        "versus",
        " vs ",
    )
    return len(words) <= 18 and not any(marker in lower_question for marker in complex_markers)


def _effective_iterations(question: str, requested: int) -> int:
    if _is_simple_question(question):
        return min(requested, 4)
    return min(requested, RATE_LIMIT_SAFE_MAX_ITERATIONS)


def _friendly_error(exc: Exception) -> str:
    message = str(exc)
    if "429" in message or "rate_limit_exceeded" in message.lower():
        return (
            "Research stopped because the configured Groq model rate limit was "
            "reached. The run was bounded to avoid repeated retries. Try again "
            "shortly or select Fast research."
        )
    logger.exception("Research job failed", exc_info=exc)
    return "Research could not be completed due to an internal service error."


def _job_to_model(raw: Dict[str, Any]) -> ResearchJob:
    return ResearchJob(
        id=raw["id"],
        question=raw["question"],
        model=raw.get("model"),
        max_iterations=raw.get("max_iterations") or 6,
        status=raw.get("status") or "queued",
        created_at=raw.get("created_at") or datetime.now(timezone.utc).isoformat(),
        updated_at=raw.get("updated_at") or datetime.now(timezone.utc).isoformat(),
        events=raw.get("events") or [],
        evidence=raw.get("evidence") or [],
        report=raw.get("report"),
        error=raw.get("error"),
        token_usage=raw.get("token_usage") or {},
    )


def _add_event(job_id: str, event_type: str, payload: Any) -> None:
    with _cancel_lock:
        if _cancel_flags.get(job_id) and event_type != "job_cancelled":
            raise JobCancelled()
    job_store.add_event(job_id, event_type, payload)
    job_store.set_evidence(job_id, evidence_snapshot())


def _run_job(job_id: str, request: ResearchRequest) -> None:
    set_job_evidence_ledger([])
    job_store.update_job(job_id, status="running")

    try:
        with _cancel_lock:
            if _cancel_flags.get(job_id):
                return

        result = run_research_graph(
            question=request.question,
            model_name=request.model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            max_iterations=request.max_iterations,
            event_sink=lambda kind, data: _add_event(job_id, kind, data),
        )
        output = result.get("answer", "")
        token_usage = result.get("token_usage") or {}

        with _cancel_lock:
            cancelled = _cancel_flags.get(job_id, False)
        if not cancelled:
            job_store.update_job(
                job_id,
                status="completed",
                report=output,
                token_usage=token_usage,
            )
            job_store.set_evidence(job_id, evidence_snapshot())
    except JobCancelled:
        return
    except Exception as exc:
        error_message = _friendly_error(exc)
        with _cancel_lock:
            cancelled = _cancel_flags.get(job_id, False)
        if not cancelled:
            job_store.update_job(
                job_id,
                status="failed",
                error=error_message,
                report=f"Research failed: {error_message}",
            )
            job_store.set_evidence(job_id, evidence_snapshot())
            try:
                _add_event(job_id, "job_failed", {"error": error_message})
            except JobCancelled:
                return


@app.on_event("startup")
def _startup() -> None:
    job_store.initialize()


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(_dashboard)


@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "groq_configured": str(bool(os.getenv("GROQ_API_KEY"))).lower(),
        "storage": "sqlite",
    }


@app.post(
    "/api/research",
    response_model=ResearchJob,
    status_code=202,
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def start_research(request: ResearchRequest) -> ResearchJob:
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured.")
    job_id = uuid.uuid4().hex
    effective_iterations = _effective_iterations(request.question, request.max_iterations)
    raw = job_store.create_job(
        job_id=job_id,
        question=request.question,
        model=request.model,
        max_iterations=effective_iterations,
    )
    with _cancel_lock:
        _cancel_flags[job_id] = False
    # Patch request iterations to effective value for the worker.
    worker_request = ResearchRequest(
        question=request.question,
        model=request.model,
        max_iterations=effective_iterations,
    )
    threading.Thread(target=_run_job, args=(job_id, worker_request), daemon=True).start()
    return _job_to_model(raw)


@app.get(
    "/api/research/{job_id}",
    response_model=ResearchJob,
    dependencies=[Depends(require_api_key)],
)
def get_research(job_id: str) -> ResearchJob:
    raw = job_store.get_job(job_id)
    if raw is None:
        raise HTTPException(status_code=404, detail="Research job not found.")
    return _job_to_model(raw)


@app.get(
    "/api/research/{job_id}/events",
    dependencies=[Depends(require_api_key)],
)
def get_events(job_id: str) -> Dict[str, Any]:
    job = get_research(job_id)
    return {"job_id": job_id, "status": job.status, "events": job.events}


@app.get(
    "/api/research",
    dependencies=[Depends(require_api_key)],
)
def list_research(limit: int = 20) -> Dict[str, Any]:
    return {"jobs": job_store.list_recent_jobs(limit=min(limit, 50))}


@app.post(
    "/api/research/{job_id}/cancel",
    response_model=ResearchJob,
    dependencies=[Depends(require_api_key)],
)
def cancel_research(job_id: str) -> ResearchJob:
    raw = job_store.get_job(job_id)
    if raw is None:
        raise HTTPException(status_code=404, detail="Research job not found.")
    if raw["status"] in ("queued", "running"):
        with _cancel_lock:
            _cancel_flags[job_id] = True
        job_store.update_job(job_id, status="cancelled", error="Job cancelled by user.")
        job_store.add_event(job_id, "job_cancelled", {"message": "Job cancelled by user."})
    refreshed = job_store.get_job(job_id) or raw
    return _job_to_model(refreshed)


@app.post(
    "/api/research/{job_id}/retry",
    response_model=ResearchJob,
    status_code=202,
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def retry_research(job_id: str) -> ResearchJob:
    raw = job_store.get_job(job_id)
    if raw is None:
        raise HTTPException(status_code=404, detail="Research job not found.")
    return start_research(
        ResearchRequest(
            question=raw["question"],
            model=raw.get("model"),
            max_iterations=raw.get("max_iterations") or 6,
        )
    )
