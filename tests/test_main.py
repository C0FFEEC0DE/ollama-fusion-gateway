"""Tests for FastAPI app factory, auth, body-size guard and lifecycle."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pytest_httpx import HTTPXMock

from ollama_fusion_gateway.main import BodySizeMiddleware, _auth, _load_app_config, create_app


def test_auth_allows_when_no_token() -> None:
    from ollama_fusion_gateway.config import GatewayConfig

    _auth("anything", GatewayConfig())


def test_auth_rejects_wrong_token() -> None:
    from fastapi import HTTPException

    from ollama_fusion_gateway.config import GatewayConfig

    with pytest.raises(HTTPException) as exc_info:
        _auth("Bearer wrong", GatewayConfig(auth_token="secret"))
    assert exc_info.value.status_code == 401


def test_auth_rejects_missing_token() -> None:
    from fastapi import HTTPException

    from ollama_fusion_gateway.config import GatewayConfig

    with pytest.raises(HTTPException) as exc_info:
        _auth(None, GatewayConfig(auth_token="secret"))
    assert exc_info.value.status_code == 401


def test_body_size_middleware_rejects_by_content_length() -> None:
    async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        pass

    app = BodySizeMiddleware(inner_app, max_body_size=10)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b""}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "path": "/",
        "headers": [(b"content-length", b"100")],
    }

    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 413


def test_body_size_middleware_ignores_invalid_content_length() -> None:
    async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        pass

    app = BodySizeMiddleware(inner_app, max_body_size=10)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b""}

    async def send(message: dict[str, Any]) -> None:
        pass

    scope = {
        "type": "http",
        "path": "/",
        "headers": [(b"content-length", b"not-a-number")],
    }

    asyncio.run(app(scope, receive, send))


def test_body_size_middleware_rejects_chunked_body() -> None:
    received: list[dict[str, Any]] = []

    async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        while True:
            msg = await receive()
            received.append(msg)
            if not msg.get("more_body", False):
                break

    app = BodySizeMiddleware(inner_app, max_body_size=5)

    calls = 0

    async def receive() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"type": "http.request", "body": b"123456", "more_body": True}
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "path": "/",
        "headers": [],
    }

    with pytest.raises(RuntimeError, match="Request body too large"):
        asyncio.run(app(scope, receive, send))


def test_body_size_middleware_ignores_non_http() -> None:
    async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        pass

    app = BodySizeMiddleware(inner_app, max_body_size=1)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"large body"}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {"type": "lifespan", "path": "/", "headers": []}

    asyncio.run(app(scope, receive, send))
    assert not sent


def test_create_app_uses_cwd_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_keys = ["OLLAMA_BASE_URL", "GATEWAY_PORT"]
    for key in env_keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        json.dumps(
            {
                "ollama": {"base_url": "http://cwd-ollama/v1"},
                "gateway": {"port": 9001},
            }
        )
    )
    cfg = _load_app_config()
    assert cfg["ollama"]["base_url"] == "http://cwd-ollama/v1"
    assert cfg["gateway"]["port"] == 9001
    os.remove(config_path)


def test_create_app_accepts_custom_config() -> None:
    cfg = {
        "ollama": {"base_url": "http://custom/v1"},
        "gateway": {"host": "127.0.0.1", "port": 8000},
        "search": {"provider": "brave", "api_key": "k", "max_results": 3},
        "fusion": {"default_preset": "general-high"},
    }
    app = create_app(config=cfg)
    assert app.state.state.gateway.host == "127.0.0.1"


@pytest.mark.asyncio
async def test_lifecycle_closes_client() -> None:
    app = create_app()
    client = app.state.state.client
    closed = False

    async def _close() -> None:
        nonlocal closed
        closed = True

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(client, "close", _close)
    # Trigger lifespan shutdown.
    with TestClient(app):
        pass
    assert closed
    monkeypatch.undo()


def test_main_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import uvicorn

    # Ensure the module is not already loaded as __main__, which causes
    # a RuntimeWarning from runpy when it reuses a cached submodule.
    sys.modules.pop("ollama_fusion_gateway.main", None)

    calls: list[tuple[Any, ...]] = []

    def _fake_run(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(uvicorn, "run", _fake_run)

    # Execute main.py as __main__ to trigger the uvicorn.run block.
    import runpy

    runpy.run_module("ollama_fusion_gateway.main", run_name="__main__")
    assert calls


def test_resolve_fusion_preset_dict() -> None:
    from ollama_fusion_gateway.config import FusionConfig, FusionPreset
    from ollama_fusion_gateway.fusion.presets import PresetManager
    from ollama_fusion_gateway.main import _resolve_fusion_preset

    presets = PresetManager(
        FusionConfig(
            default_preset="test",
            presets={
                "test": FusionPreset(panel=["a"], judge="j", final="f"),
            },
        )
    )
    preset = _resolve_fusion_preset("qwen3:32b", {"enabled": True, "preset": "test"}, presets)
    assert preset is not None
    assert preset.judge == "j"


def _test_client() -> TestClient:
    from ollama_fusion_gateway.main import app

    app.state.state.client.config.base_url = "http://mock-ollama/v1"
    app.state.state.client.client.base_url = "http://mock-ollama/v1"
    return TestClient(app)


def test_fusion_preset_via_dict_body() -> None:
    app = create_app()
    # Mock orchestrator to avoid real LLM calls.
    from ollama_fusion_gateway.fusion.orchestrator import FusionResult

    async def _mock_run(*args: Any, **kwargs: Any) -> FusionResult:
        return FusionResult(
            content="dict fusion",
            model="m",
            answers=[],
            analysis={
                "consensus": [],
                "contradictions": [],
                "partial_coverage": [],
                "unique_insights": [],
                "blind_spots": [],
            },
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    app.state.state.orchestrator.run = _mock_run

    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3:32b",
            "messages": [{"role": "user", "content": "Hi"}],
            "fusion": {"enabled": True, "preset": "general-high"},
        },
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "dict fusion"


def test_chat_completions_invalid_json() -> None:
    response = _test_client().post(
        "/v1/chat/completions",
        headers={"content-type": "application/json"},
        content="not json",
    )
    assert response.status_code == 400


def test_chat_completions_validation_error() -> None:
    response = _test_client().post(
        "/v1/chat/completions",
        json={"model": "qwen3:32b", "messages": "not a list"},
    )
    assert response.status_code == 422


def test_list_models_dedupes_duplicates(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="http://mock-ollama/v1/models",
        json={
            "object": "list",
            "data": [
                {"id": "dup", "owned_by": "test"},
                {"id": "dup", "owned_by": "test"},
            ],
        },
    )
    response = _test_client().get("/v1/models")
    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["data"]]
    assert ids.count("dup") == 1
