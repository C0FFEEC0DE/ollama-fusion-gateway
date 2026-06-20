"""Tool schemas and helpers for Fusion panel models."""

from __future__ import annotations

from typing import Any

WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for up-to-date information relevant to the user's question. "
            "Use this when the answer may require facts, current events, or sources beyond "
            "your training data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A concise, specific search query.",
                }
            },
            "required": ["query"],
        },
    },
}


TOOLS = [WEB_SEARCH_TOOL]
