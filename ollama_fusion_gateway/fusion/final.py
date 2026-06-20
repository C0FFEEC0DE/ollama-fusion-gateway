"""Final answer synthesis prompt."""

from __future__ import annotations

import json
from typing import Any

from ..ollama_client import OllamaClient


def build_final_prompt(
    question: str,
    answers: list[tuple[str, str]],
    analysis: dict[str, list[str]],
    conversation_context: str = "",
) -> str:
    numbered = "\n\n".join(
        f"### Answer from model '{model}':\n{content}" for model, content in answers
    )
    analysis_json = json.dumps(analysis, ensure_ascii=False, indent=2)
    context_section = (
        f"\n\nEarlier conversation context:\n{conversation_context}" if conversation_context else ""
    )
    return f"""You are synthesizing a final answer from a panel of experts.

Original question:
{question}

Panel answers:
{numbered}

Judge's structured analysis:
{analysis_json}{context_section}

Write a final, comprehensive answer to the original question. Resolve contradictions when possible, incorporate unique insights, and address blind spots if you can do so safely. Be concise but thorough. Do not mention the panel or the judge in your answer; present the result as a single coherent response. If earlier conversation context is provided, ensure your answer is consistent with it."""


async def run_final(
    client: OllamaClient,
    final_model: str,
    question: str,
    answers: list[tuple[str, str]],
    analysis: dict[str, list[str]],
    conversation_context: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Call final model and return full completion response."""
    prompt = build_final_prompt(question, answers, analysis, conversation_context)
    return await client.chat_completion(
        model=final_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
