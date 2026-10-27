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


app = FastAPI(title="Multi-Agent Research Assistant API", version="1.0.0")
logger = logging.getLogger(__name__)
if config.cors_origins():
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

_jobs: Dict[str, ResearchJob] = {}
_jobs_lock = threading.Lock()
_dashboard = Path(__file__).parent.parent / "dashboard" / "index.html"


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


def _prune_jobs() -> None:
    cutoff = datetime.now(timezone.utc).timestamp() - config.job_ttl_seconds()
    finished = sorted(
        (job for job in _jobs.values() if job.status in ("completed", "failed", "cancelled")),
        key=lambda job: job.created_at,
    )
    for job in finished:
        expired = datetime.fromisoformat(job.updated_at).timestamp() < cutoff
        if expired or len(_jobs) > config.max_stored_jobs():
            del _jobs[job.id]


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
    return len(words) <= 18 and not any(
        marker in lower_question for marker in complex_markers
    )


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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _add_event(job_id: str, event_type: str, payload: Any) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        if job.status == "cancelled" and event_type != "job_cancelled":
            raise JobCancelled()
        job.events.append({"type": event_type, "timestamp": _now(), "data": payload})
        job.updated_at = _now()
        job.evidence = evidence_snapshot()


def _run_job(job_id: str, request: ResearchRequest) -> None:
    # Initialize thread-isolated evidence ledger for this research job
    set_job_evidence_ledger([])

    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or job.status == "cancelled":
            return
        job.status = "running"
        job.updated_at = _now()
        max_iterations = job.max_iterations

    try:
        with _jobs_lock:
            if _jobs[job_id].status == "cancelled":
                return

        result = run_research_graph(
            question=request.question,
            model_name=request.model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            max_iterations=max_iterations,
            event_sink=lambda kind, data: _add_event(job_id, kind, data),
        )
        output = result.get("answer", "")

        with _jobs_lock:
            job = _jobs[job_id]
            if job.status != "cancelled":
                job.status = "completed"
                job.report = output
                job.evidence = evidence_snapshot()
                job.updated_at = _now()
    except JobCancelled:
        return
    except Exception as exc:
        error_message = _friendly_error(exc)
        with _jobs_lock:
            job = _jobs[job_id]
            if job.status != "cancelled":
                job.status = "failed"
                job.error = error_message
                job.report = f"Research failed: {error_message}"
                job.evidence = evidence_snapshot()
                job.updated_at = _now()
        try:
            _add_event(job_id, "job_failed", {"error": error_message})
        except JobCancelled:
            return


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(_dashboard)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "groq_configured": str(bool(os.getenv("GROQ_API_KEY"))).lower()}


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
    timestamp = _now()
    effective_iterations = _effective_iterations(
        request.question, request.max_iterations
    )
    job = ResearchJob(
        id=job_id,
        question=request.question,
        model=request.model,
        max_iterations=effective_iterations,
        status="queued",
        created_at=timestamp,
        updated_at=timestamp,
    )
    with _jobs_lock:
        _prune_jobs()
        _jobs[job_id] = job
    threading.Thread(target=_run_job, args=(job_id, request), daemon=True).start()
    return job


@app.get(
    "/api/research/{job_id}",
    response_model=ResearchJob,
    dependencies=[Depends(require_api_key)],
)
def get_research(job_id: str) -> ResearchJob:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Research job not found.")
        return job


@app.get(
    "/api/research/{job_id}/events",
    dependencies=[Depends(require_api_key)],
)
def get_events(job_id: str) -> Dict[str, Any]:
    job = get_research(job_id)
    return {"job_id": job_id, "status": job.status, "events": job.events}


@app.post(
    "/api/research/{job_id}/cancel",
    response_model=ResearchJob,
    dependencies=[Depends(require_api_key)],
)
def cancel_research(job_id: str) -> ResearchJob:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Research job not found.")
        should_cancel = job.status in ("queued", "running")
        if should_cancel:
            job.status = "cancelled"
            job.error = "Job cancelled by user."
            job.updated_at = _now()
        snapshot = job.model_copy(deep=True)
    if should_cancel:
        _add_event(job_id, "job_cancelled", {"message": "Job cancelled by user."})
        with _jobs_lock:
            snapshot = _jobs[job_id].model_copy(deep=True)
    return snapshot


@app.post(
    "/api/research/{job_id}/retry",
    response_model=ResearchJob,
    status_code=202,
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def retry_research(job_id: str) -> ResearchJob:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Research job not found.")
        question = job.question
        model = job.model
        max_iterations = job.max_iterations
    return start_research(
        ResearchRequest(
            question=question,
            model=model,
            max_iterations=max_iterations,
        )
    )
