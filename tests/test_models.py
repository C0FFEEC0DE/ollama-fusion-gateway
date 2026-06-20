"""Tests for OpenAI-compatible request/response models."""

from __future__ import annotations

from typing import Any

from ollama_fusion_gateway.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    CompletionRequest,
    EmbeddingRequest,
    Message,
    ModelInfo,
    ModelsResponse,
)


def test_chat_request_parses_messages() -> None:
    data: dict[str, Any] = {
        "model": "ollama-fusion/general-high",
        "messages": [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hi"},
        ],
        "temperature": 0.7,
        "stream": True,
        "fusion": {"enabled": True, "preset": "general-high"},
    }
    req = ChatCompletionRequest(**data)
    assert req.model == "ollama-fusion/general-high"
    assert len(req.messages) == 2
    assert req.messages[0].role == "system"
    assert req.stream is True
    assert req.fusion is not None
    assert req.fusion.enabled is True
    assert req.fusion.preset == "general-high"


def test_chat_request_default_stream_false() -> None:
    req = ChatCompletionRequest(model="qwen3:32b", messages=[])
    assert req.stream is False


def test_chat_response_serialization() -> None:
    resp = ChatCompletionResponse(
        id="chatcmpl-123",
        created=1,
        model="ollama-fusion",
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content="Hello"),
                finish_reason="stop",
            )
        ],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    dumped = resp.model_dump()
    assert dumped["object"] == "chat.completion"
    assert dumped["choices"][0]["message"]["content"] == "Hello"


def test_completion_request_accepts_string_and_list() -> None:
    req1 = CompletionRequest(model="m", prompt="hello")
    req2 = CompletionRequest(model="m", prompt=["a", "b"])
    assert req1.prompt == "hello"
    assert req2.prompt == ["a", "b"]


def test_embedding_request_accepts_various_inputs() -> None:
    req1 = EmbeddingRequest(model="m", input="hello")
    req2 = EmbeddingRequest(model="m", input=["hello", "world"])
    assert req1.input == "hello"
    assert req2.input == ["hello", "world"]


def test_models_response_serialization() -> None:
    resp = ModelsResponse(data=[ModelInfo(id="m1"), ModelInfo(id="m2", owned_by="ollama-cloud")])
    dumped = resp.model_dump()
    assert dumped["object"] == "list"
    assert len(dumped["data"]) == 2
    assert dumped["data"][0]["object"] == "model"
