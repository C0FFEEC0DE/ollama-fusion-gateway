"""Tests for search backends."""

from __future__ import annotations

import pytest
from pytest_httpx import HTTPXMock

from ollama_fusion_gateway.search import create_search_provider
from ollama_fusion_gateway.search.base import SearchResult
from ollama_fusion_gateway.search.brave import BraveSearch
from ollama_fusion_gateway.search.searxng import SearxngSearch
from ollama_fusion_gateway.search.serper import SerperSearch


def test_brave_search_formats_results() -> None:
    search = BraveSearch(api_key="test", max_results=2)
    results = [
        SearchResult(title="T1", url="http://u1", snippet="S1"),
        SearchResult(title="T2", url="http://u2", snippet="S2"),
    ]
    formatted = search.format_results(results)
    assert "T1" in formatted
    assert "http://u1" in formatted
    assert "No web search results found." not in formatted


def test_brave_search_no_results() -> None:
    search = BraveSearch(api_key="test", max_results=2)
    assert "No web search results found." in search.format_results([])


def test_create_search_provider_brave() -> None:
    provider = create_search_provider("brave", "key", 5)
    assert isinstance(provider, BraveSearch)


def test_create_search_provider_serper() -> None:
    provider = create_search_provider("serper", "key", 5)
    assert isinstance(provider, SerperSearch)


def test_create_search_provider_searxng() -> None:
    provider = create_search_provider("searxng", None, 5, "http://searxng.local")
    assert isinstance(provider, SearxngSearch)


def test_create_search_provider_unknown() -> None:
    with pytest.raises(ValueError):
        create_search_provider("unknown", "key", 5)


def test_search_provider_requires_credentials() -> None:
    with pytest.raises(ValueError, match="Brave Search requires an API key"):
        BraveSearch(api_key=None)
    with pytest.raises(ValueError, match="Serper requires an API key"):
        SerperSearch(api_key=None)
    with pytest.raises(ValueError, match="SearXNG requires a base_url"):
        SearxngSearch(base_url="")


@pytest.mark.asyncio
async def test_brave_search_mocked(httpx_mock: HTTPXMock) -> None:
    search = BraveSearch(api_key="test-key", max_results=2)
    httpx_mock.add_response(
        url="https://api.search.brave.com/res/v1/web/search?q=hello&count=2&offset=0&mkt=en-US&safesearch=moderate",
        json={
            "web": {
                "results": [{"title": "Title", "url": "http://example.com", "description": "Desc"}]
            }
        },
    )
    results = await search.search("hello")
    assert len(results) == 1
    assert results[0].title == "Title"
    await search.close()


@pytest.mark.asyncio
async def test_serper_search_mocked(httpx_mock: HTTPXMock) -> None:
    search = SerperSearch(api_key="test-key", max_results=2)
    httpx_mock.add_response(
        url="https://google.serper.dev/search",
        json={"organic": [{"title": "Title", "link": "http://example.com", "snippet": "Desc"}]},
    )
    results = await search.search("hello")
    assert len(results) == 1
    assert results[0].title == "Title"
    assert results[0].url == "http://example.com"
    await search.close()


@pytest.mark.asyncio
async def test_searxng_search_mocked(httpx_mock: HTTPXMock) -> None:
    search = SearxngSearch(base_url="http://searxng.local", max_results=2)
    httpx_mock.add_response(
        url="http://searxng.local/search?q=hello&format=json&pageno=1",
        json={"results": [{"title": "Title", "url": "http://example.com", "content": "Desc"}]},
    )
    results = await search.search("hello")
    assert len(results) == 1
    assert results[0].title == "Title"
    await search.close()
