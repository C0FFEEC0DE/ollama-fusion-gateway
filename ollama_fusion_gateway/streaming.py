"""SSE streaming helpers for OpenAI-compatible responses."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any


def sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def stream_fusion_response(
    content: str,
    model: str,
    usage: dict[str, int] | None = None,
    chunk_size: int = 8,
) -> AsyncIterator[str]:
    """Stream a fully-generated Fusion answer as OpenAI SSE chunks."""
    created = int(time.time())
    id_ = f"chatcmpl-{time.time():.6f}"

    for i in range(0, len(content), chunk_size):
        chunk = content[i : i + chunk_size]
        data = {
            "id": id_,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": chunk},
                    "finish_reason": None,
                }
            ],
        }
        yield sse(data)

    # Final chunk.
    final_data: dict[str, Any] = {
        "id": id_,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    if usage:
        final_data["usage"] = usage
    yield sse(final_data)
    yield "data: [DONE]\n\n"
