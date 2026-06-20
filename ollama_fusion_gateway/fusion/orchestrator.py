"""Fusion orchestration: panel -> judge -> final."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, cast

from ..config import FusionConfig, FusionPreset
from ..ollama_client import (
    OllamaClient,
    build_usage,
    extract_message_content,
    extract_tool_calls,
    make_openai_id,
)
from ..search.base import SearchProvider
from .final import run_final
from .judge import run_judge
from .tooling import TOOLS


def _add_usage(
    total: dict[str, int] | None,
    usage: dict[str, int] | None,
) -> dict[str, int]:
    """Accumulate token usage fields into a single dict."""
    if usage is None:
        return total or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if total is None:
        return dict(usage)
    return {
        "prompt_tokens": total.get("prompt_tokens", 0) + usage.get("prompt_tokens", 0),
        "completion_tokens": total.get("completion_tokens", 0) + usage.get("completion_tokens", 0),
        "total_tokens": total.get("total_tokens", 0) + usage.get("total_tokens", 0),
    }


class FusionResult:
    def __init__(
        self,
        content: str,
        model: str,
        answers: list[tuple[str, str]],
        analysis: dict[str, list[str]],
        usage: dict[str, int],
        finish_reason: str = "stop",
    ) -> None:
        self.content = content
        self.model = model
        self.answers = answers
        self.analysis = analysis
        self.usage = usage
        self.finish_reason = finish_reason

    def to_openai_response(self) -> dict[str, Any]:
        """Convert FusionResult to OpenAI chat completion response."""
        return {
            "id": make_openai_id(),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": self.content},
                    "finish_reason": self.finish_reason,
                }
            ],
            "usage": self.usage,
        }


class FusionOrchestrator:
    def __init__(
        self,
        client: OllamaClient,
        config: FusionConfig,
        search_provider: SearchProvider | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.search_provider = search_provider

    async def run(
        self,
        preset: FusionPreset,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> FusionResult:
        """Execute full Fusion pipeline."""
        if not preset.panel:
            raise ValueError(
                f"Fusion preset '{preset.description or 'unknown'}' has an empty panel"
            )

        question = self._extract_last_user_message(messages)

        # Determine effective params.
        eff_temperature = temperature if temperature is not None else preset.temperature
        eff_max_tokens = max_tokens if max_tokens is not None else preset.max_tokens

        # 1. Run panel in parallel with full conversation context.
        panel_results = await self._run_panel(
            preset=preset,
            messages=messages,
            temperature=eff_temperature,
            max_tokens=eff_max_tokens,
        )

        if not panel_results or all(not success for _, _, _, success in panel_results):
            # Total failure fallback.
            return FusionResult(
                content="All models in the Fusion panel failed to respond.",
                model=preset.final,
                answers=[],
                analysis={
                    "consensus": [],
                    "contradictions": [],
                    "partial_coverage": [],
                    "unique_insights": [],
                    "blind_spots": ["panel failure"],
                },
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                finish_reason="error",
            )

        answers = [(model, content) for model, content, _, _ in panel_results]
        usages: list[dict[str, int] | None] = [usage for _, _, usage, _ in panel_results]

        # 2. Judge analysis.
        try:
            analysis, judge_usage = await run_judge(
                client=self.client,
                judge_model=preset.judge,
                question=question,
                answers=answers,
                temperature=eff_temperature,
                max_tokens=eff_max_tokens,
            )
            usages.append(judge_usage)
        except Exception:
            # Fallback: use a minimal analysis derived from answers.
            analysis = self._fallback_analysis(answers)

        # 3. Final answer with conversation context.
        conversation_context = self._format_conversation(messages)
        try:
            final_response = await run_final(
                client=self.client,
                final_model=preset.final,
                question=question,
                answers=answers,
                analysis=analysis,
                conversation_context=conversation_context,
                temperature=eff_temperature,
                max_tokens=eff_max_tokens,
            )
            final_content = extract_message_content(final_response)
            usages.append(final_response.get("usage"))
        except Exception as exc:
            # Fallback to the first panel answer if final fails.
            final_content = answers[0][1] if answers else f"Final model failed: {exc}"

        total_usage = build_usage(usages)
        model_id = f"ollama-fusion/{'+'.join(preset.panel)}"

        return FusionResult(
            content=final_content,
            model=model_id,
            answers=answers,
            analysis=analysis,
            usage=total_usage,
        )

    async def _run_panel(
        self,
        preset: FusionPreset,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
    ) -> list[tuple[str, str, dict[str, int] | None, bool]]:
        """Run all panel models in parallel, returning (model, content, usage, success)."""
        tasks = [
            self._run_panel_model(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            for model in preset.panel
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        output: list[tuple[str, str, dict[str, int] | None, bool]] = []
        for model, result in zip(preset.panel, results, strict=True):
            if isinstance(result, Exception):
                output.append((model, f"[Model {model} failed: {result}]", None, False))
            else:
                content, usage = cast(tuple[str, dict[str, int] | None], result)
                output.append((model, content, usage, True))
        return output

    async def _run_panel_model(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
    ) -> tuple[str, dict[str, int] | None]:
        """Run a single panel model with optional tool-calling loop.

        Returns the final content and the aggregated token usage across all
        chat completion turns (including intermediate tool-calling turns).
        """
        # Work on a copy so tool-calling mutations don't leak between models.
        messages = list(messages)
        default_query = self._extract_last_user_message(messages)

        tools = TOOLS if self.config.tool_use and self.search_provider else None
        tool_choice = "auto" if tools else None

        total_usage: dict[str, int] | None = None

        tool_calls_count = 0
        while tool_calls_count < self.config.max_tool_calls:
            response = await self.client.chat_completion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
            )
            total_usage = _add_usage(total_usage, response.get("usage"))
            message = response["choices"][0]["message"]
            content = message.get("content") or ""
            tool_calls = extract_tool_calls(response)

            if not tool_calls:
                return content, total_usage

            # Append assistant message with tool calls.
            messages.append(message)

            # Execute each tool call and append results.
            for call in tool_calls:
                function = call.get("function") or {}
                tool_name = function.get("name")
                try:
                    raw_args = function.get("arguments", "{}")
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    args = {}

                if tool_name == "web_search" and self.search_provider:
                    query = args.get("query", default_query)
                    try:
                        results = await self.search_provider.search(query)
                        result_text = self.search_provider.format_results(results)
                    except Exception as exc:
                        result_text = f"web_search failed: {exc}"
                else:
                    result_text = f"Tool '{tool_name}' is not available."

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", "unknown"),
                        "content": result_text,
                    }
                )

            tool_calls_count += 1

        # Final call without tools after loop.
        response = await self.client.chat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_usage = _add_usage(total_usage, response.get("usage"))
        return extract_message_content(response), total_usage

    def _extract_last_user_message(self, messages: list[dict[str, Any]]) -> str:
        """Extract the last user message content as the core question."""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return msg.get("content") or ""
        return ""

    def _fallback_analysis(self, answers: list[tuple[str, str]]) -> dict[str, list[str]]:
        """Minimal analysis when judge fails."""
        return {
            "consensus": ["Panel provided responses; judge step failed."],
            "contradictions": [],
            "partial_coverage": [],
            "unique_insights": [f"Model {model} contributed an answer." for model, _ in answers],
            "blind_spots": ["Judge analysis unavailable due to an error."],
        }

    def _format_conversation(self, messages: list[dict[str, Any]]) -> str:
        """Format conversation history for inclusion in final prompt."""
        lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content") or ""
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
