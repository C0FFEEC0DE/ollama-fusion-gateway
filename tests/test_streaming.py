"""Tests for SSE streaming helpers."""

from __future__ import annotations

import json

import pytest

from ollama_fusion_gateway.streaming import sse, stream_fusion_response


def test_sse_format() -> None:
    data = {"id": "x", "choices": []}
    assert sse(data) == f"data: {json.dumps(data)}\n\n"


@pytest.mark.asyncio
async def test_stream_fusion_response() -> None:
    chunks = []
    async for chunk in stream_fusion_response(
        content="Hello world",
        model="ollama-fusion",
        usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        chunk_size=5,
    ):
        chunks.append(chunk)

    # "Hello world" (11 chars) / 5 = 3 chunks + final + DONE
    assert len(chunks) == 5
    assert all(chunk.startswith("data: ") for chunk in chunks[:-1])
    assert chunks[-1] == "data: [DONE]\n\n"

    # Parse first chunk
    first = json.loads(chunks[0][6:].strip())
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"]["content"] == "Hello"


@pytest.mark.asyncio
async def test_stream_fusion_response_final_usage() -> None:
    chunks = []
    async for chunk in stream_fusion_response(
        content="x",
        model="m",
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    ):
        chunks.append(chunk)

    final = json.loads(chunks[-2][6:].strip())
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["usage"]["total_tokens"] == 2
