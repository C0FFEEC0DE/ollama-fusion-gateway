"""Production middleware: CORS, request logging, rate limiting, body-size guard."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)


class MetricsCollector:
    """In-memory request metrics for the /metrics endpoint."""

    def __init__(self) -> None:
        self.requests_total = 0
        self.requests_by_status: dict[int, int] = {}
        self.rate_limit_hits = 0

    def record_request(self, status_code: int) -> None:
        self.requests_total += 1
        self.requests_by_status[status_code] = self.requests_by_status.get(status_code, 0) + 1

    def record_rate_limit(self) -> None:
        self.rate_limit_hits += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "requests_total": self.requests_total,
            "requests_by_status": self.requests_by_status,
            "rate_limit_hits": self.rate_limit_hits,
        }


def _client_ip(request: Request) -> str:
    """Best-effort client IP, honoring X-Forwarded-For when behind a proxy."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    return request.client.host if request.client else "unknown"


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log incoming requests and their outcomes with timing."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        path = request.url.path
        method = request.method
        client_ip = _client_ip(request)

        logger.info(
            "request started",
            extra={
                "method": method,
                "path": path,
                "client_ip": client_ip,
            },
        )

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - start) * 1000
            logger.exception(
                "request failed",
                extra={
                    "method": method,
                    "path": path,
                    "client_ip": client_ip,
                    "duration_ms": round(duration_ms, 2),
                },
            )
            raise

        duration_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "request completed",
            extra={
                "method": method,
                "path": path,
                "status_code": response.status_code,
                "client_ip": client_ip,
                "duration_ms": round(duration_ms, 2),
            },
        )
        metrics = getattr(request.app.state, "metrics", None)
        if isinstance(metrics, MetricsCollector):
            metrics.record_request(response.status_code)
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory token-bucket rate limiter keyed by client IP.

    Honors X-Forwarded-For. Not distributed — suitable for single-instance
    deployments. For a cluster, replace with a shared store (Redis) backend.
    """

    def __init__(
        self,
        app: Any,
        requests_per_minute: int = 120,
        burst_size: int | None = None,
    ) -> None:
        super().__init__(app)
        self.requests_per_minute = max(requests_per_minute, 1)
        self.burst_size = burst_size or self.requests_per_minute
        self._buckets: dict[str, dict[str, float]] = {}

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        client_ip = _client_ip(request)
        now = time.time()
        bucket = self._buckets.setdefault(
            client_ip, {"tokens": float(self.burst_size), "updated": now}
        )

        elapsed = now - bucket["updated"]
        refill = elapsed * (self.requests_per_minute / 60.0)
        bucket["tokens"] = min(bucket["tokens"] + refill, self.burst_size)
        bucket["updated"] = now

        if bucket["tokens"] < 1.0:
            logger.warning(
                "rate limit exceeded",
                extra={"client_ip": client_ip, "path": request.url.path},
            )
            metrics = getattr(request.app.state, "metrics", None)
            if isinstance(metrics, MetricsCollector):
                metrics.record_rate_limit()
            return Response(
                status_code=429,
                content=b"Rate limit exceeded",
                media_type="text/plain",
            )

        bucket["tokens"] -= 1.0
        return await call_next(request)


def add_production_middleware(
    app: FastAPI,
    *,
    cors_origins: list[str] | None = None,
    max_body_size: int = 20 * 1024 * 1024,  # 20 MB
    rate_limit_rpm: int = 120,
) -> None:
    """Attach production middleware to the FastAPI app."""
    app.state.metrics = MetricsCollector()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(RateLimitMiddleware, requests_per_minute=rate_limit_rpm)
    app.state.max_body_size = max_body_size
