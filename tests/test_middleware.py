"""Tests for production middleware."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from ollama_fusion_gateway.middleware import (
    MetricsCollector,
    RateLimitMiddleware,
    RequestLoggingMiddleware,
    _client_ip,
)


def test_metrics_collector_counts() -> None:
    metrics = MetricsCollector()
    metrics.record_request(200)
    metrics.record_request(200)
    metrics.record_request(500)
    metrics.record_rate_limit()
    assert metrics.as_dict() == {
        "requests_total": 3,
        "requests_by_status": {200: 2, 500: 1},
        "rate_limit_hits": 1,
    }


@pytest.mark.asyncio
async def test_request_logging_middleware_logs_request() -> None:
    app = FastAPI()
    app.state.metrics = MetricsCollector()
    app.add_middleware(RequestLoggingMiddleware)

    @app.get("/test")
    async def handler() -> dict[str, str]:
        return {"ok": "true"}

    client = TestClient(app)
    response = client.get("/test")
    assert response.status_code == 200
    assert app.state.metrics.requests_total == 1
    assert app.state.metrics.requests_by_status[200] == 1


@pytest.mark.asyncio
async def test_rate_limit_middleware_blocks_excess_requests() -> None:
    app = FastAPI()
    app.state.metrics = MetricsCollector()
    app.add_middleware(RateLimitMiddleware, requests_per_minute=2, burst_size=2)

    @app.get("/test")
    async def handler() -> dict[str, str]:
        return {"ok": "true"}

    client = TestClient(app)
    assert client.get("/test").status_code == 200
    assert client.get("/test").status_code == 200
    assert client.get("/test").status_code == 429
    assert app.state.metrics.rate_limit_hits == 1


def test_cors_headers_on_preflight() -> None:
    from ollama_fusion_gateway.main import create_app

    app = create_app()
    client = TestClient(app)
    response = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": "http://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert "access-control-allow-origin" in response.headers


@pytest.mark.asyncio
async def test_request_logging_middleware_logs_exception() -> None:
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)

    @app.get("/fail")
    async def handler() -> dict[str, str]:
        raise RuntimeError("boom")

    client = TestClient(app)
    with pytest.raises(RuntimeError):
        client.get("/fail")


def test_client_ip_x_forwarded_for() -> None:
    request = Request(
        scope={"type": "http", "headers": [(b"x-forwarded-for", b"1.2.3.4, 5.6.7.8")]}
    )
    assert _client_ip(request) == "1.2.3.4"


def test_client_ip_x_real_ip() -> None:
    request = Request(scope={"type": "http", "headers": [(b"x-real-ip", b"9.8.7.6")]})
    assert _client_ip(request) == "9.8.7.6"


def test_client_ip_direct() -> None:
    request = Request(scope={"type": "http", "headers": [], "client": ("127.0.0.1", 1234)})
    assert _client_ip(request) == "127.0.0.1"


def test_client_ip_unknown() -> None:
    request = Request(scope={"type": "http", "headers": []})
    assert _client_ip(request) == "unknown"
