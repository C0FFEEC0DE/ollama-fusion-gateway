"""Search backends for Fusion tool-calling."""

from __future__ import annotations

from typing import Any, cast

from .base import SearchProvider
from .brave import BraveSearch

__all__ = ["SearchProvider", "BraveSearch", "create_search_provider"]


_REGISTRY: dict[str, Any] = {
    "brave": "ollama_fusion_gateway.search.brave.BraveSearch",
    "serper": "ollama_fusion_gateway.search.serper.SerperSearch",
    "searxng": "ollama_fusion_gateway.search.searxng.SearxngSearch",
}


def _import_class(dotted_path: str) -> Any:
    module_path, class_name = dotted_path.rsplit(".", 1)
    module = __import__(module_path, fromlist=[class_name])
    return getattr(module, class_name)


def create_search_provider(
    provider: str, api_key: str | None, max_results: int, base_url: str | None = None
) -> SearchProvider:
    """Create a search provider by name."""
    if provider not in _REGISTRY:
        raise ValueError(f"Unknown search provider: {provider}")
    cls = _import_class(_REGISTRY[provider])
    if provider == "searxng":
        return cast(SearchProvider, cls(base_url=base_url or "", max_results=max_results))
    return cast(SearchProvider, cls(api_key=api_key, max_results=max_results))
