"""Serper (Google Search API) backend."""

from __future__ import annotations

from typing import Any

from .base import SearchProvider, SearchResult


class SerperSearch(SearchProvider):
    """Serper.dev Google Search API provider.

    Docs: https://serper.dev/overview
    """

    def __init__(self, api_key: str | None = None, max_results: int = 5) -> None:
        super().__init__(max_results=max_results)
        if not api_key:
            raise ValueError("Serper requires an API key")
        self.api_key = api_key
        self.base_url = "https://google.serper.dev/search"

    async def search(self, query: str) -> list[SearchResult]:
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "q": query,
            "num": self.max_results,
        }
        response = await self._client.post(self.base_url, headers=headers, json=payload)
        response.raise_for_status()
        data: dict[str, Any] = response.json()

        results: list[SearchResult] = []
        for item in data.get("organic", [])[: self.max_results]:
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                )
            )
        return results
