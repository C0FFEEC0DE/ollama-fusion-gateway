"""Tests for Ollama client helpers and basic behavior."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest
from fastapi import Request
from fastapi.responses import StreamingResponse
from httpx import HTTPError, HTTPStatusError, TimeoutException
from httpx import Response as HttpxResponse
from pytest_httpx import HTTPXMock
from starlette.datastructures import Headers

from ollama_fusion_gateway.config import OllamaConfig
from ollama_fusion_gateway.ollama_client import (
    OllamaClient,
    build_usage,
    extract_message_content,
    extract_tool_calls,
    make_openai_id,
)


def _make_request(body: bytes, content_type: bytes = b"application/json") -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": Headers(raw=[(b"content-type", content_type)]).raw,
    }

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


async def _stream_chunks(response: StreamingResponse) -> bytes:
    chunks: list[bytes] = []
    async for chunk in response.body_iterator:
        chunks.append(cast(bytes, chunk))
    return b"".join(chunks)


def test_extract_message_content_happy() -> None:
    completion = {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}
    assert extract_message_content(completion) == "Hello"


def test_extract_message_content_missing() -> None:
    assert extract_message_content({}) == ""
    assert extract_message_content({"choices": []}) == ""


def test_extract_tool_calls_happy() -> None:
    completion = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_1", "function": {"name": "web_search"}}],
                }
            }
        ]
    }
    assert len(extract_tool_calls(completion)) == 1


def test_extract_tool_calls_missing() -> None:
    assert extract_tool_calls({}) == []


def test_build_usage_aggregates() -> None:
    usages = [
        {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        {"prompt_tokens": 5, "completion_tokens": 15, "total_tokens": 20},
        None,
    ]
    total = build_usage(usages)
    assert total == {
        "prompt_tokens": 15,
        "completion_tokens": 35,
        "total_tokens": 50,
    }


def test_make_openai_id_format() -> None:
    id_ = make_openai_id()
    assert id_.startswith("chatcmpl-")
    assert len(id_) > len("chatcmpl-")


def test_ollama_client_semaphore_limit() -> None:
    cfg = OllamaConfig(max_concurrent_requests=3)
    client = OllamaClient(cfg)
    assert client._semaphore._value == 3


@pytest.mark.asyncio
async def test_ollama_client_close() -> None:
    cfg = OllamaConfig()
    client = OllamaClient(cfg)
    await client.close()


@pytest.mark.asyncio
async def test_proxy_drops_incoming_authorization(
    httpx_mock: HTTPXMock,
) -> None:
    """Gateway auth token must not be forwarded to Ollama Cloud."""
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)

    httpx_mock.add_response(url="http://upstream/v1/chat/completions", json={})

    request = _make_request(b'{"model":"m","messages":[]}')
    # Add authorization header manually since _make_request doesn't support extras.
    request.scope["headers"] = Headers(
        raw=[
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer gateway-token"),
        ]
    ).raw

    await client.proxy_request(request, "/chat/completions")

    sent = httpx_mock.get_requests(url="http://upstream/v1/chat/completions")[0]
    assert "gateway-token" not in sent.headers.get("authorization", "")
    await client.close()


@pytest.mark.asyncio
async def test_chat_completion_hits_upstream(httpx_mock: HTTPXMock) -> None:
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_response(
        url="http://upstream/v1/chat/completions",
        json={
            "choices": [{"message": {"role": "assistant", "content": "Hi"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )

    response = await client.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "Hi"}],
        temperature=0.5,
        max_tokens=10,
    )

    assert response["choices"][0]["message"]["content"] == "Hi"
    assert response["usage"]["total_tokens"] == 2
    await client.close()


@pytest.mark.asyncio
async def test_list_models_hits_upstream(httpx_mock: HTTPXMock) -> None:
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_response(
        url="http://upstream/v1/models",
        json={"object": "list", "data": [{"id": "model-a", "owned_by": "test"}]},
    )

    models = await client.list_models()
    assert len(models) == 1
    assert models[0]["id"] == "model-a"
    await client.close()


@pytest.mark.asyncio
async def test_list_models_falls_back_to_models_key(httpx_mock: HTTPXMock) -> None:
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_response(
        url="http://upstream/v1/models",
        json={"models": [{"name": "model-b"}]},
    )

    models = await client.list_models()
    assert len(models) == 1
    assert models[0]["name"] == "model-b"
    await client.close()


@pytest.mark.asyncio
async def test_chat_completion_optional_params(httpx_mock: HTTPXMock) -> None:
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_response(url="http://upstream/v1/chat/completions", json={"choices": []})

    await client.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "Hi"}],
        tools=[{"type": "function", "function": {"name": "web_search"}}],
        tool_choice="auto",
        response_format={"type": "json_object"},
    )

    sent = httpx_mock.get_requests(url="http://upstream/v1/chat/completions")[0]
    body = json.loads(sent.content)
    assert body["tools"] == [{"type": "function", "function": {"name": "web_search"}}]
    assert body["tool_choice"] == "auto"
    assert body["response_format"] == {"type": "json_object"}
    await client.close()


@pytest.mark.asyncio
async def test_proxy_streaming_timeout_emits_sse_error(
    httpx_mock: HTTPXMock,
) -> None:
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)

    httpx_mock.add_exception(TimeoutException("timeout"), url="http://upstream/v1/chat/completions")

    request = _make_request(b'{"model":"m","messages":[],"stream":true}')
    response = await client.proxy_request(request, "/chat/completions")
    stream_response = cast(StreamingResponse, response)
    assert stream_response.headers.get("content-type") == "text/event-stream; charset=utf-8"
    chunks = await _stream_chunks(stream_response)
    assert b"Ollama timeout" in chunks
    await client.close()


@pytest.mark.asyncio
async def test_proxy_streaming_http_error_emits_sse_error(
    httpx_mock: HTTPXMock,
) -> None:
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)

    httpx_mock.add_response(
        url="http://upstream/v1/chat/completions",
        status_code=500,
        text="boom",
    )

    request = _make_request(b'{"model":"m","messages":[],"stream":true}')
    response = await client.proxy_request(request, "/chat/completions")
    stream_response = cast(StreamingResponse, response)
    chunks = await _stream_chunks(stream_response)
    assert b"Ollama returned" in chunks
    await client.close()


@pytest.mark.asyncio
async def test_proxy_non_streaming_errors_raise_http_exception(
    httpx_mock: HTTPXMock,
) -> None:
    from fastapi import HTTPException

    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_response(
        url="http://upstream/v1/chat/completions",
        status_code=500,
        text="boom",
    )

    request = _make_request(b'{"model":"m","messages":[]}')
    with pytest.raises(HTTPException) as exc_info:
        await client.proxy_request(request, "/chat/completions")
    assert exc_info.value.status_code == 500
    await client.close()


@pytest.mark.asyncio
async def test_proxy_non_streaming_timeout(
    httpx_mock: HTTPXMock,
) -> None:
    from fastapi import HTTPException

    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_exception(TimeoutException("timeout"), url="http://upstream/v1/chat/completions")

    request = _make_request(b'{"model":"m","messages":[]}')
    with pytest.raises(HTTPException) as exc_info:
        await client.proxy_request(request, "/chat/completions")
    assert exc_info.value.status_code == 504
    await client.close()


@pytest.mark.asyncio
async def test_proxy_non_json_body_uses_content(
    httpx_mock: HTTPXMock,
) -> None:
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_response(url="http://upstream/v1/proxy", text="ok")

    request = _make_request(b"raw body", content_type=b"text/plain")
    await client.proxy_request(request, "/proxy")
    sent = httpx_mock.get_requests(url="http://upstream/v1/proxy")[0]
    assert sent.content == b"raw body"
    await client.close()


@pytest.mark.asyncio
async def test_proxy_non_streaming_http_error(
    httpx_mock: HTTPXMock,
) -> None:
    from fastapi import HTTPException
    from httpx import ConnectError

    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)
    httpx_mock.add_exception(
        ConnectError("connection failed"), url="http://upstream/v1/chat/completions"
    )

    request = _make_request(b'{"model":"m","messages":[]}')
    with pytest.raises(HTTPException) as exc_info:
        await client.proxy_request(request, "/chat/completions")
    assert exc_info.value.status_code == 502
    await client.close()


@pytest.mark.asyncio
async def test_proxy_streaming_http_error_during_iter(
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover defensive catch of httpx.HTTPError during streaming iteration."""
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)

    class _BrokenStream:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        async def __aenter__(self) -> _BrokenStream:
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def aiter_bytes(self) -> AsyncIterator[bytes]:
            if False:
                yield b""
            raise HTTPError("stream broken")

    monkeypatch.setattr(client.client, "stream", lambda *args, **kwargs: _BrokenStream())

    request = _make_request(b'{"model":"m","messages":[],"stream":true}')
    response = await client.proxy_request(request, "/chat/completions")
    stream_response = cast(StreamingResponse, response)
    chunks = await _stream_chunks(stream_response)
    assert b"Ollama connection error" in chunks
    await client.close()


@pytest.mark.asyncio
async def test_proxy_streaming_http_status_error_during_iter(
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover defensive catch of httpx.HTTPStatusError during streaming iteration."""
    cfg = OllamaConfig(base_url="http://upstream/v1")
    client = OllamaClient(cfg)

    class _StatusErrorStream:
        status_code = 200

        async def aread(self) -> bytes:
            return b"upstream error"

        async def __aenter__(self) -> _StatusErrorStream:
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def aiter_bytes(self) -> AsyncIterator[bytes]:
            if False:
                yield b""
            raise HTTPStatusError(
                "upstream error",
                request=None,  # type: ignore[arg-type]
                response=HttpxResponse(status_code=500, text="upstream error"),
            )

    monkeypatch.setattr(client.client, "stream", lambda *args, **kwargs: _StatusErrorStream())

    request = _make_request(b'{"model":"m","messages":[],"stream":true}')
    response = await client.proxy_request(request, "/chat/completions")
    stream_response = cast(StreamingResponse, response)
    chunks = await _stream_chunks(stream_response)
    assert b"Ollama returned" in chunks
    assert b"500" in chunks
    await client.close()
