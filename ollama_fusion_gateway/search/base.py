"""Base search provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchProvider(ABC):
    """Abstract web search provider with a shared async HTTP client."""

    def __init__(self, max_results: int = 5) -> None:
        self.max_results = max_results
        self._client = httpx.AsyncClient(timeout=30.0)

    async def close(self) -> None:
        await self._client.aclose()

    @abstractmethod
    async def search(self, query: str) -> list[SearchResult]:
        """Execute search and return results."""

    def format_results(self, results: list[SearchResult]) -> str:
        """Format search results as context string for LLM."""
        if not results:
            return "No web search results found."
        lines: list[str] = []
        for i, r in enumerate(results, 1):
            lines.append(f"[{i}] {r.title}\nURL: {r.url}\n{r.snippet}\n")
        return "\n".join(lines)
