"""Brave web search backend."""

from __future__ import annotations

from typing import Any

from .base import SearchProvider, SearchResult


class BraveSearch(SearchProvider):
    """Brave Search API provider.

    Docs: https://api.search.brave.com/api/v1/web/search
    """

    def __init__(self, api_key: str | None = None, max_results: int = 5) -> None:
        super().__init__(max_results=max_results)
        if not api_key:
            raise ValueError("Brave Search requires an API key")
        self.api_key = api_key
        self.base_url = "https://api.search.brave.com/res/v1/web/search"

    async def search(self, query: str) -> list[SearchResult]:
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
        }
        params: dict[str, str | int] = {
            "q": query,
            "count": self.max_results,
            "offset": 0,
            "mkt": "en-US",
            "safesearch": "moderate",
        }
        response = await self._client.get(self.base_url, headers=headers, params=params)
        response.raise_for_status()
        data: dict[str, Any] = response.json()

        results: list[SearchResult] = []
        for item in data.get("web", {}).get("results", [])[: self.max_results]:
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("description", ""),
                )
            )
        return results
