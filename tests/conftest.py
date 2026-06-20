"""Shared test fixtures."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from ollama_fusion_gateway.config import FusionConfig, FusionPreset, OllamaConfig
from ollama_fusion_gateway.ollama_client import OllamaClient

# Tests must be isolated from any project .env file or exported env vars that
# may exist in the developer environment. Pydantic Settings reads
# OLLAMA_FUSION_ENV_FILE to decide which dotenv file (if any) to load.
_ENV_KEYS = {
    "OLLAMA_BASE_URL",
    "OLLAMA_API_KEY",
    "OLLAMA_TIMEOUT",
    "OLLAMA_MAX_CONCURRENT_REQUESTS",
    "GATEWAY_HOST",
    "GATEWAY_PORT",
    "GATEWAY_AUTH_TOKEN",
    "SEARCH_PROVIDER",
    "SEARCH_API_KEY",
    "SEARCH_MAX_RESULTS",
    "SEARCH_BASE_URL",
    "OLLAMA_FUSION_ENV_FILE",
}


@pytest.fixture(scope="session", autouse=True)
def _isolate_test_environment() -> Iterator[None]:
    """Snapshot env vars, clear them for tests, and restore afterwards."""
    original: dict[str, str | None] = {k: os.environ.get(k) for k in _ENV_KEYS}
    for key in _ENV_KEYS:
        os.environ.pop(key, None)
    # Prevent Pydantic Settings from loading a project .env file during tests.
    os.environ["OLLAMA_FUSION_ENV_FILE"] = ""
    yield
    for key in _ENV_KEYS:
        os.environ.pop(key, None)
        value = original[key]
        if value is not None:
            os.environ[key] = value


@pytest.fixture
def ollama_config() -> OllamaConfig:
    return OllamaConfig(
        base_url="http://localhost:11434/v1",
        api_key="test-key",
        timeout=5.0,
        max_concurrent_requests=10,
    )


@pytest.fixture
def ollama_client(ollama_config: OllamaConfig) -> OllamaClient:
    return OllamaClient(ollama_config)


@pytest.fixture
def fusion_config() -> FusionConfig:
    return FusionConfig(
        default_preset="test",
        max_tool_calls=2,
        tool_use=True,
        presets={
            "test": FusionPreset(
                description="Test preset",
                panel=["model-a", "model-b"],
                judge="model-judge",
                final="model-final",
                temperature=0.5,
                max_tokens=100,
            )
        },
    )
