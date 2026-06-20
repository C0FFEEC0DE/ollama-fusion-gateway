"""Tests for Fusion orchestration."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from ollama_fusion_gateway.config import FusionConfig, FusionPreset
from ollama_fusion_gateway.fusion.judge import build_judge_prompt, parse_judge_analysis
from ollama_fusion_gateway.fusion.orchestrator import FusionOrchestrator, _add_usage
from ollama_fusion_gateway.ollama_client import OllamaClient


def _make_completion(
    content: str, tool_calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls or [],
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }


def test_build_judge_prompt_contains_keys() -> None:
    prompt = build_judge_prompt("What is 2+2?", [("a", "4"), ("b", "four")])
    assert "consensus" in prompt
    assert "contradictions" in prompt
    assert "unique_insights" in prompt
    assert "blind_spots" in prompt


def test_parse_judge_analysis() -> None:
    raw = """
```json
{
  "consensus": ["2+2=4"],
  "contradictions": [],
  "partial_coverage": [],
  "unique_insights": [],
  "blind_spots": []
}
```
"""
    analysis = parse_judge_analysis(raw)
    assert analysis["consensus"] == ["2+2=4"]
    assert analysis["contradictions"] == []


def test_parse_judge_analysis_raw_json() -> None:
    analysis = parse_judge_analysis('{"consensus": ["a"]}')
    assert analysis["consensus"] == ["a"]


def test_parse_judge_analysis_falls_back_to_braces() -> None:
    analysis = parse_judge_analysis('prefix {"consensus": ["b"]} suffix')
    assert analysis["consensus"] == ["b"]


def test_parse_judge_analysis_raises_when_unparseable() -> None:
    with pytest.raises(ValueError):
        parse_judge_analysis("not json")


def test_parse_judge_analysis_braces_also_invalid() -> None:
    with pytest.raises(ValueError):
        parse_judge_analysis("prefix {not valid json} suffix")


def test_add_usage_accumulates() -> None:
    total = _add_usage(None, {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
    assert total == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    total = _add_usage(total, {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 6})
    assert total == {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 9}
    assert _add_usage(total, None) == total


def test_orchestrator_format_conversation(
    ollama_client: OllamaClient,
) -> None:
    from ollama_fusion_gateway.config import FusionConfig
    from ollama_fusion_gateway.fusion.orchestrator import FusionOrchestrator

    orchestrator = FusionOrchestrator(ollama_client, FusionConfig())
    formatted = orchestrator._format_conversation(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    )
    assert "user: Hi" in formatted
    assert "assistant: Hello" in formatted


def test_orchestrator_extract_last_user_message_empty(
    ollama_client: OllamaClient,
) -> None:
    from ollama_fusion_gateway.config import FusionConfig
    from ollama_fusion_gateway.fusion.orchestrator import FusionOrchestrator

    orchestrator = FusionOrchestrator(ollama_client, FusionConfig())
    assert orchestrator._extract_last_user_message([{"role": "system", "content": "Hi"}]) == ""


def test_parse_judge_analysis_ensure_array_normalizes() -> None:
    analysis = parse_judge_analysis('{"consensus": "single", "contradictions": 123}')
    assert analysis["consensus"] == ["single"]
    assert analysis["contradictions"] == []


@pytest.mark.asyncio
async def test_orchestrator_basic_flow(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                # Panel model-a
                _make_completion("Answer A"),
                # Panel model-b
                _make_completion("Answer B"),
                # Judge
                _make_completion(
                    json.dumps(
                        {
                            "consensus": ["both answered"],
                            "contradictions": [],
                            "partial_coverage": [],
                            "unique_insights": ["A insight"],
                            "blind_spots": [],
                        }
                    )
                ),
                # Final
                _make_completion("Final synthesized answer"),
            ]
        ),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "What is 2+2?"}],
    )

    assert result.content == "Final synthesized answer"
    assert len(result.answers) == 2
    assert result.analysis["consensus"] == ["both answered"]
    assert result.usage["total_tokens"] == 120  # 3*30 + 30


@pytest.mark.asyncio
async def test_orchestrator_with_tool_search(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                # First panel call returns tool call
                _make_completion(
                    "",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query": "latest AI news"}',
                            },
                            "type": "function",
                        }
                    ],
                ),
                # Second panel call after tool result
                _make_completion("Answer with search"),
                # Other panel model
                _make_completion("Answer B"),
                # Judge
                _make_completion(
                    json.dumps(
                        {
                            "consensus": [],
                            "contradictions": [],
                            "partial_coverage": [],
                            "unique_insights": [],
                            "blind_spots": [],
                        }
                    )
                ),
                # Final
                _make_completion("Final"),
            ]
        ),
    )

    search = AsyncMock()
    search.search = AsyncMock(return_value=[])
    search.format_results = lambda results: "No results"

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=search)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "News?"}],
    )

    assert result.content == "Final"
    search.search.assert_awaited_once_with("latest AI news")


@pytest.mark.asyncio
async def test_orchestrator_preserves_conversation_history(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ollama_client
    captured_messages: list[list[dict[str, Any]]] = []

    async def _capture_and_respond(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_messages.append(kwargs.get("messages", []))
        return _make_completion("Panel answer")

    monkeypatch.setattr(client, "chat_completion", AsyncMock(side_effect=_capture_and_respond))

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    messages = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Follow-up"},
    ]
    await orchestrator.run(preset=preset, messages=messages)

    # Each panel model should have received the full conversation history.
    assert len(captured_messages) >= 2  # at least the two panel calls
    for panel_call in captured_messages[:2]:
        assert len(panel_call) == 4
        assert panel_call[0]["role"] == "system"
        assert panel_call[-1]["content"] == "Follow-up"


@pytest.mark.asyncio
async def test_orchestrator_empty_panel_raises(
    fusion_config: FusionConfig, ollama_client: OllamaClient
) -> None:
    client = ollama_client
    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    empty_preset = FusionPreset(panel=[], judge="j", final="f")
    with pytest.raises(ValueError):
        await orchestrator.run(preset=empty_preset, messages=[{"role": "user", "content": "Hi"}])


@pytest.mark.asyncio
async def test_orchestrator_aggregates_usage_across_tool_turns(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Token usage should be summed across the tool-calling turn and final turn."""
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                _make_completion(
                    "",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query": "x"}',
                            },
                            "type": "function",
                        }
                    ],
                ),
                _make_completion("Answer with search"),
                _make_completion("Answer B"),
                _make_completion(
                    json.dumps(
                        {
                            "consensus": [],
                            "contradictions": [],
                            "partial_coverage": [],
                            "unique_insights": [],
                            "blind_spots": [],
                        }
                    )
                ),
                _make_completion("Final"),
            ]
        ),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "News?"}],
    )

    # Each chat completion contributes 30 tokens. The first panel model makes 2 calls,
    # so its usage alone should be 60. Total = panel(60+30) + judge(30) + final(30) = 150.
    assert result.usage["total_tokens"] == 150


@pytest.mark.asyncio
async def test_orchestrator_falls_back_when_judge_fails(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the judge model fails, the pipeline should continue with fallback analysis."""
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                _make_completion("Answer A"),
                _make_completion("Answer B"),
                Exception("judge failed"),
                _make_completion("Final answer"),
            ]
        ),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "What is 2+2?"}],
    )

    assert result.content == "Final answer"
    assert result.analysis["blind_spots"] == ["Judge analysis unavailable due to an error."]


@pytest.mark.asyncio
async def test_orchestrator_falls_back_when_final_fails(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the final model fails, return the first panel answer as fallback."""
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                _make_completion("Answer A"),
                _make_completion("Answer B"),
                _make_completion(
                    json.dumps(
                        {
                            "consensus": ["both answered"],
                            "contradictions": [],
                            "partial_coverage": [],
                            "unique_insights": [],
                            "blind_spots": [],
                        }
                    )
                ),
                Exception("final failed"),
            ]
        ),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "What is 2+2?"}],
    )

    assert result.content == "Answer A"


@pytest.mark.asyncio
async def test_orchestrator_full_panel_failure(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If every panel model fails, return a graceful error result."""
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(side_effect=[Exception("model-a failed"), Exception("model-b failed")]),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "What is 2+2?"}],
    )

    assert "failed" in result.content
    assert result.finish_reason == "error"


@pytest.mark.asyncio
async def test_orchestrator_malformed_tool_call(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed tool calls should not crash the panel model."""
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                _make_completion(
                    "",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {"name": "web_search", "arguments": "not json"},
                        }
                    ],
                ),
                _make_completion("Recovered answer"),
                _make_completion("Answer B"),
                _make_completion(
                    json.dumps(
                        {
                            "consensus": [],
                            "contradictions": [],
                            "partial_coverage": [],
                            "unique_insights": [],
                            "blind_spots": [],
                        }
                    )
                ),
                _make_completion("Final"),
            ]
        ),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert result.content == "Final"


@pytest.mark.asyncio
async def test_orchestrator_unknown_tool_name(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown tool names should return a graceful unavailable message."""
    client = ollama_client
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                _make_completion(
                    "",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {"name": "unknown_tool", "arguments": "{}"},
                        }
                    ],
                ),
                _make_completion("Recovered answer"),
                _make_completion("Answer B"),
                _make_completion(
                    json.dumps(
                        {
                            "consensus": [],
                            "contradictions": [],
                            "partial_coverage": [],
                            "unique_insights": [],
                            "blind_spots": [],
                        }
                    )
                ),
                _make_completion("Final"),
            ]
        ),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert result.content == "Final"


@pytest.mark.asyncio
async def test_orchestrator_tool_loop_exhaustion(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the model keeps requesting tool calls, stop after max_tool_calls."""
    client = ollama_client
    tool_call = {
        "id": "call_1",
        "function": {"name": "web_search", "arguments": '{"query": "x"}'},
    }
    # First max_tool_calls responses all contain a tool call; final call returns content.
    side_effects = [
        _make_completion("", tool_calls=[tool_call]) for _ in range(fusion_config.max_tool_calls)
    ]
    side_effects.extend(
        [
            _make_completion("Answer after loop"),
            _make_completion("Answer B"),
            _make_completion(
                json.dumps(
                    {
                        "consensus": [],
                        "contradictions": [],
                        "partial_coverage": [],
                        "unique_insights": [],
                        "blind_spots": [],
                    }
                )
            ),
            _make_completion("Final"),
        ]
    )
    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(side_effect=side_effects),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=None)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert result.content == "Final"


@pytest.mark.asyncio
async def test_orchestrator_search_provider_failure(
    fusion_config: FusionConfig,
    ollama_client: OllamaClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If web_search call throws, panel model gets an error message."""
    client = ollama_client
    search = AsyncMock()
    search.search = AsyncMock(side_effect=RuntimeError("search down"))
    search.format_results = lambda results: "No results"

    monkeypatch.setattr(
        client,
        "chat_completion",
        AsyncMock(
            side_effect=[
                _make_completion(
                    "",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                        }
                    ],
                ),
                _make_completion("Recovered answer"),
                _make_completion("Answer B"),
                _make_completion(
                    json.dumps(
                        {
                            "consensus": [],
                            "contradictions": [],
                            "partial_coverage": [],
                            "unique_insights": [],
                            "blind_spots": [],
                        }
                    )
                ),
                _make_completion("Final"),
            ]
        ),
    )

    orchestrator = FusionOrchestrator(client, fusion_config, search_provider=search)
    preset = fusion_config.presets["test"]
    result = await orchestrator.run(
        preset=preset,
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert result.content == "Final"
    search.search.assert_awaited_once()
