"""Judge prompt and JSON analysis parsing."""

from __future__ import annotations

import json
import re
from typing import Any, cast

from ..ollama_client import OllamaClient


def build_judge_prompt(question: str, answers: list[tuple[str, str]]) -> str:
    numbered = "\n\n".join(
        f"### Answer from model '{model}':\n{content}" for model, content in answers
    )
    return f"""You are an expert judge evaluating multiple AI responses to the same question.

Your task is to compare the responses and produce a structured JSON analysis.

Question:
{question}

{numbered}

Analyze the responses carefully. Output ONLY a JSON object with exactly these keys:
- "consensus": array of strings — points that most or all models agree on
- "contradictions": array of strings — points where models disagree or give conflicting information
- "partial_coverage": array of strings — topics only some models covered, not all
- "unique_insights": array of strings — valuable points found in only one model's answer
- "blind_spots": array of strings — important aspects of the question that none of the models addressed

Each value must be an array of short strings. Do not include explanations outside the JSON. Wrap the JSON in a ```json ... ``` code block."""


def _extract_json(text: str) -> dict[str, Any]:
    """Extract JSON from markdown code block or raw text."""
    # Try fenced code block first.
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    candidate = match.group(1) if match else text
    candidate = candidate.strip()
    try:
        return cast(dict[str, Any], json.loads(candidate))
    except json.JSONDecodeError:
        pass

    # Try to find the first { ... } object.
    match = re.search(r"(\{.*\})", candidate, re.DOTALL)
    if match:
        try:
            return cast(dict[str, Any], json.loads(match.group(1)))
        except json.JSONDecodeError:
            pass
    raise ValueError("Could not parse judge response as JSON")


def _ensure_array(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [value]
    return []


def parse_judge_analysis(text: str) -> dict[str, list[str]]:
    """Parse judge response and normalize fields."""
    parsed = _extract_json(text)
    return {
        "consensus": _ensure_array(parsed.get("consensus")),
        "contradictions": _ensure_array(parsed.get("contradictions")),
        "partial_coverage": _ensure_array(parsed.get("partial_coverage")),
        "unique_insights": _ensure_array(parsed.get("unique_insights")),
        "blind_spots": _ensure_array(parsed.get("blind_spots")),
    }


async def run_judge(
    client: OllamaClient,
    judge_model: str,
    question: str,
    answers: list[tuple[str, str]],
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[dict[str, list[str]], dict[str, int] | None]:
    """Call judge model and parse analysis. Returns (analysis, usage)."""
    prompt = build_judge_prompt(question, answers)
    response = await client.chat_completion(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    content = response["choices"][0]["message"]["content"]
    return parse_judge_analysis(content), response.get("usage")
