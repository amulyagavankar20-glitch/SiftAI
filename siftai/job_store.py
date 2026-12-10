"""SQLite-backed durable job store for research jobs, events, and reports."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_JOB_DB = Path(__file__).parent.parent / "data" / "jobs.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(path: Path = DEFAULT_JOB_DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def initialize(path: Path = DEFAULT_JOB_DB) -> None:
    with _connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                model TEXT,
                max_iterations INTEGER DEFAULT 6,
                status TEXT NOT NULL,
                report TEXT,
                error TEXT,
                token_usage TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS job_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS job_evidence (
                job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                evidence_json TEXT NOT NULL
            );
            """
        )


def create_job(
    job_id: str,
    question: str,
    model: Optional[str],
    max_iterations: int,
    path: Path = DEFAULT_JOB_DB,
) -> Dict[str, Any]:
    initialize(path)
    ts = _now()
    with _connect(path) as conn:
        conn.execute(
            "INSERT INTO jobs(id, question, model, max_iterations, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'queued', ?, ?)",
            (job_id, question, model, max_iterations, ts, ts),
        )
    return get_job(job_id, path) or {}


def update_job(
    job_id: str,
    *,
    status: Optional[str] = None,
    report: Optional[str] = None,
    error: Optional[str] = None,
    token_usage: Optional[Dict[str, int]] = None,
    path: Path = DEFAULT_JOB_DB,
) -> None:
    initialize(path)
    fields = ["updated_at = ?"]
    values: List[Any] = [_now()]
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if report is not None:
        fields.append("report = ?")
        values.append(report)
    if error is not None:
        fields.append("error = ?")
        values.append(error)
    if token_usage is not None:
        fields.append("token_usage = ?")
        values.append(json.dumps(token_usage))
    values.append(job_id)
    with _connect(path) as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", values)


def add_event(
    job_id: str,
    event_type: str,
    payload: Any,
    path: Path = DEFAULT_JOB_DB,
) -> None:
    initialize(path)
    with _connect(path) as conn:
        conn.execute(
            "INSERT INTO job_events(job_id, event_type, payload, created_at) VALUES (?, ?, ?, ?)",
            (job_id, event_type, json.dumps(payload), _now()),
        )
        conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (_now(), job_id))


def set_evidence(job_id: str, evidence: List[Dict[str, Any]], path: Path = DEFAULT_JOB_DB) -> None:
    initialize(path)
    with _connect(path) as conn:
        conn.execute(
            "INSERT INTO job_evidence(job_id, evidence_json) VALUES (?, ?) "
            "ON CONFLICT(job_id) DO UPDATE SET evidence_json = excluded.evidence_json",
            (job_id, json.dumps(evidence)),
        )


def get_job(job_id: str, path: Path = DEFAULT_JOB_DB) -> Optional[Dict[str, Any]]:
    initialize(path)
    with _connect(path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        events = conn.execute(
            "SELECT event_type, payload, created_at FROM job_events WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
        evidence_row = conn.execute(
            "SELECT evidence_json FROM job_evidence WHERE job_id = ?", (job_id,)
        ).fetchone()

    evidence = json.loads(evidence_row["evidence_json"]) if evidence_row else []
    token_usage = {}
    try:
        token_usage = json.loads(row["token_usage"] or "{}")
    except json.JSONDecodeError:
        token_usage = {}

    return {
        "id": row["id"],
        "question": row["question"],
        "model": row["model"],
        "max_iterations": row["max_iterations"],
        "status": row["status"],
        "report": row["report"],
        "error": row["error"],
        "token_usage": token_usage,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "events": [
            {
                "type": e["event_type"],
                "timestamp": e["created_at"],
                "data": json.loads(e["payload"]),
            }
            for e in events
        ],
        "evidence": evidence,
    }


def list_recent_jobs(limit: int = 20, path: Path = DEFAULT_JOB_DB) -> List[Dict[str, Any]]:
    initialize(path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT id, question, status, created_at, updated_at FROM jobs "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
