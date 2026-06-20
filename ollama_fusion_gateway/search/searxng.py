"""SearXNG self-hosted search backend."""

from __future__ import annotations

from typing import Any

from .base import SearchProvider, SearchResult


class SearxngSearch(SearchProvider):
    """SearXNG JSON search API provider."""

    def __init__(self, base_url: str, max_results: int = 5) -> None:
        super().__init__(max_results=max_results)
        if not base_url:
            raise ValueError("SearXNG requires a base_url")
        self.base_url = base_url.rstrip("/")

    async def search(self, query: str) -> list[SearchResult]:
        params: dict[str, str | int] = {
            "q": query,
            "format": "json",
            "pageno": 1,
        }
        response = await self._client.get(f"{self.base_url}/search", params=params)
        response.raise_for_status()
        data: dict[str, Any] = response.json()

        results: list[SearchResult] = []
        for item in data.get("results", [])[: self.max_results]:
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("content", ""),
                )
            )
        return results
