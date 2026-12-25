"""API authentication, rate limiting, and request security."""

import os
import secrets
import threading
import time
from collections import defaultdict, deque
from math import ceil

from dotenv import load_dotenv
from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

load_dotenv()

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="API key configured through the API_KEY environment variable.",
)


def require_api_key(
    api_key: str | None = Security(api_key_header),
) -> bool:
    """Require a valid API key for protected endpoints."""

    expected_key = os.getenv("API_KEY", "").strip()

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )

    if not api_key or not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return True


class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        if max_requests < 1 or window_seconds < 1:
            raise ValueError("Rate-limit settings must be positive.")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, client_id: str, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""

        current_time = time.monotonic() if now is None else now
        cutoff = current_time - self.window_seconds

        with self.lock:
            timestamps = self.requests[client_id]

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                retry_after = max(
                    1,
                    ceil(timestamps[0] + self.window_seconds - current_time),
                )
                return False, retry_after

            timestamps.append(current_time)
            return True, 0


def _read_positive_int(name: str, default: int) -> int:
    """Read a positive integer setting from the environment."""

    raw_value = os.getenv(name, str(default))

    try:
        value = int(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer.") from error

    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")

    return value


rate_limiter = RateLimiter(
    max_requests=_read_positive_int("RATE_LIMIT_REQUESTS", 60),
    window_seconds=_read_positive_int("RATE_LIMIT_WINDOW_SECONDS", 60),
)


def enforce_rate_limit(request: Request) -> None:
    """Apply a rate limit based on the direct client IP address."""

    client_id = (
        request.client.host
        if request.client is not None
        else "unknown"
    )

    allowed, retry_after = rate_limiter.allow(client_id)

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )
