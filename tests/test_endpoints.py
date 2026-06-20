"""Integration tests for FastAPI endpoints with mocked backends."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pytest_httpx import HTTPXMock

from ollama_fusion_gateway.fusion.orchestrator import FusionResult
from ollama_fusion_gateway.main import app


def _models_response(models: list[str]) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "owned_by": "ollama-cloud"} for m in models],
    }


def _chat_response(content: str) -> dict[str, Any]:
    return {
        "id": "ollama-123",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide TestClient with mocked Ollama config."""
    os.environ["OLLAMA_BASE_URL"] = "http://mock-ollama/v1"
    os.environ["OLLAMA_API_KEY"] = "mock-key"
    os.environ["SEARCH_PROVIDER"] = "brave"
    os.environ["SEARCH_API_KEY"] = "mock-search-key"

    app.state.state.client.config.base_url = "http://mock-ollama/v1"
    app.state.state.client.config.api_key = "mock-key"
    app.state.state.client.client.base_url = "http://mock-ollama/v1"
    app.state.state.client.client.headers["Authorization"] = "Bearer mock-key"
    return TestClient(app)


def test_list_models(client: TestClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="http://mock-ollama/v1/models",
        json=_models_response(["qwen3:32b", "llama3.3:70b"]),
    )
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    ids = {m["id"] for m in data["data"]}
    assert "qwen3:32b" in ids
    assert "ollama-fusion/general-high" in ids


def test_proxy_chat_completion(client: TestClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="http://mock-ollama/v1/chat/completions",
        json=_chat_response("Hello from Ollama"),
    )
    response = client.post(
        "/v1/chat/completions",
        json={"model": "qwen3:32b", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello from Ollama"


def test_fusion_chat_completion(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _mock_run(*args: Any, **kwargs: Any) -> FusionResult:
        return FusionResult(
            content="Final synthesized answer",
            model="ollama-fusion/model-a+model-b",
            answers=[("model-a", "Answer A"), ("model-b", "Answer B")],
            analysis={
                "consensus": ["both answered"],
                "contradictions": [],
                "partial_coverage": [],
                "unique_insights": [],
                "blind_spots": [],
            },
            usage={"prompt_tokens": 30, "completion_tokens": 30, "total_tokens": 60},
        )

    monkeypatch.setattr(app.state.state.orchestrator, "run", _mock_run)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "ollama-fusion/general-budget",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Final synthesized answer"
    assert body["usage"]["total_tokens"] == 60
    assert body["model"] == "ollama-fusion/model-a+model-b"


def test_fusion_chat_completion_streaming(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _mock_run(*args: Any, **kwargs: Any) -> FusionResult:
        return FusionResult(
            content="Final streamed answer",
            model="ollama-fusion/model-a+model-b",
            answers=[("model-a", "A")],
            analysis={
                "consensus": [],
                "contradictions": [],
                "partial_coverage": [],
                "unique_insights": [],
                "blind_spots": [],
            },
            usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        )

    monkeypatch.setattr(app.state.state.orchestrator, "run", _mock_run)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "ollama-fusion",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    text = response.text
    assert "data:" in text
    assert "data: [DONE]" in text

    # Reconstruct streamed content from SSE chunks.
    content_parts: list[str] = []
    for line in text.strip().splitlines():
        if line.startswith("data: ") and not line.startswith("data: [DONE]"):
            payload = json.loads(line[6:])
            delta = payload["choices"][0].get("delta", {})
            content_parts.append(delta.get("content", ""))
    assert "".join(content_parts) == "Final streamed answer"


def test_fusion_presets_endpoint(client: TestClient) -> None:
    response = client.get("/v1/fusion/presets")
    assert response.status_code == 200
    data = response.json()
    assert "general-high" in data["data"]


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metrics_endpoint(client: TestClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="http://mock-ollama/v1/models", json={"object": "list", "data": []})
    client.get("/v1/models")
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["requests_total"] >= 1
    assert "200" in data["requests_by_status"]


def test_auth_rejects_invalid_token(client: TestClient) -> None:
    original = app.state.state.gateway.auth_token
    app.state.state.gateway.auth_token = "secret"
    try:
        response = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        assert response.status_code == 401
    finally:
        app.state.state.gateway.auth_token = original


def test_proxy_chat_completion_streaming_single_request(
    client: TestClient, httpx_mock: HTTPXMock
) -> None:
    """Streaming proxy should hit Ollama Cloud exactly once, not twice."""
    httpx_mock.add_response(
        url="http://mock-ollama/v1/chat/completions",
        text='data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n',
        headers={"content-type": "text/event-stream"},
    )
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:32b",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert "Hi" in response.text
    requests = httpx_mock.get_requests(url="http://mock-ollama/v1/chat/completions")
    assert len(requests) == 1


def test_unknown_fusion_preset_returns_400(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "ollama-fusion/unknown-preset",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 400
    assert "Unknown Fusion preset" in response.text


def test_fusion_streaming_includes_sse_headers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _mock_run(*args: Any, **kwargs: Any) -> FusionResult:
        return FusionResult(
            content="x",
            model="ollama-fusion/m",
            answers=[("m", "x")],
            analysis={
                "consensus": [],
                "contradictions": [],
                "partial_coverage": [],
                "unique_insights": [],
                "blind_spots": [],
            },
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    monkeypatch.setattr(app.state.state.orchestrator, "run", _mock_run)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "ollama-fusion",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-cache"
    assert response.headers["X-Accel-Buffering"] == "no"


def test_proxy_completions_endpoint(client: TestClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="http://mock-ollama/v1/completions",
        json={
            "id": "c-1",
            "object": "text_completion",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "text": " completion text", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        },
    )
    response = client.post(
        "/v1/completions",
        json={"model": "qwen3:32b", "prompt": "Hi"},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["text"] == " completion text"


def test_proxy_embeddings_endpoint(client: TestClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="http://mock-ollama/v1/embeddings",
        json={
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
            "model": "test-model",
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        },
    )
    response = client.post(
        "/v1/embeddings",
        json={"model": "qwen3:32b", "input": "hello"},
    )
    assert response.status_code == 200
    assert response.json()["data"][0]["embedding"] == [0.1, 0.2]


def test_health_with_ollama_check(client: TestClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="http://mock-ollama/v1/models",
        json={"object": "list", "data": []},
    )
    response = client.get("/health?check_ollama=true")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ollama_checked"] is True
    assert body["ollama_status"] == "reachable"


def test_health_with_ollama_check_degraded(client: TestClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="http://mock-ollama/v1/models",
        status_code=503,
    )
    response = client.get("/health?check_ollama=true")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["ollama_status"] == "unreachable"
