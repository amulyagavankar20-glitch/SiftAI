"""Central settings. Kept free of heavy imports so the API doesn't pull in the legacy agent."""
import os

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_OUTPUT_TOKENS = 1000
DEFAULT_MAX_EXECUTION_TIME = 75


def api_key() -> str:
    """Key clients must send as X-API-Key. Empty = auth disabled (dev only)."""
    return os.getenv("SIFTAI_API_KEY", "")


def cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    return [o.strip() for o in raw.split(",") if o.strip()]


def rate_limit_per_minute() -> int:
    return _positive_int("RATE_LIMIT_PER_MINUTE", 10, allow_zero=True)


def job_ttl_seconds() -> int:
    return _positive_int("JOB_TTL_SECONDS", 3600)


def max_stored_jobs() -> int:
    return _positive_int("MAX_STORED_JOBS", 200)


def _positive_int(name: str, default: int, allow_zero: bool = False) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    minimum = 0 if allow_zero else 1
    return parsed if parsed >= minimum else default
