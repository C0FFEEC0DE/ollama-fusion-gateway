"""Tests for configuration loading."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from ollama_fusion_gateway.config import (
    FusionConfig,
    GatewayConfig,
    OllamaConfig,
    SearchConfig,
    _default_presets,
    _resolve_env,
    build_settings,
    load_config,
)


@pytest.fixture
def env_cleanup() -> Iterator[None]:
    """Clear relevant env vars before and after tests."""
    keys = {
        "OLLAMA_BASE_URL",
        "OLLAMA_API_KEY",
        "GATEWAY_AUTH_TOKEN",
        "SEARCH_PROVIDER",
        "SEARCH_API_KEY",
    }
    original: dict[str, str | None] = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ.pop(k, None)
    yield
    for k in keys:
        os.environ.pop(k, None)
        if original[k] is not None:
            os.environ[k] = cast(str, original[k])


def test_resolve_env_string() -> None:
    os.environ["TEST_VAR_X"] = "hello"
    assert _resolve_env("${TEST_VAR_X}") == "hello"
    del os.environ["TEST_VAR_X"]


def test_resolve_env_with_default() -> None:
    assert _resolve_env("${NONEXISTENT_VAR:-default}") == "default"


def test_load_config_uses_defaults(tmp_path: Path, env_cleanup: Iterator[None]) -> None:
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("{}")
    cfg = load_config(config_path)
    assert cfg["ollama"]["base_url"] == "http://localhost:11434/v1"
    assert cfg["gateway"]["host"] == "0.0.0.0"
    assert cfg["gateway"]["port"] == 8000


def test_load_config_from_env_overrides_yaml(tmp_path: Path, env_cleanup: Iterator[None]) -> None:
    os.environ["OLLAMA_BASE_URL"] = "http://env-ollama/v1"
    os.environ["GATEWAY_AUTH_TOKEN"] = "secret"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
ollama:
  base_url: http://yaml-ollama/v1
"""
    )
    cfg = load_config(config_path)
    assert cfg["ollama"]["base_url"] == "http://env-ollama/v1"
    assert cfg["gateway"]["auth_token"] == "secret"


def test_build_settings_types() -> None:
    config: dict[str, Any] = {
        "ollama": {"base_url": "http://ollama/v1", "api_key": "key"},
        "gateway": {"host": "127.0.0.1", "port": 9000},
        "search": {"provider": "brave", "api_key": "k", "max_results": 3},
        "fusion": {
            "default_preset": "test",
            "presets": {
                "test": {
                    "panel": ["a", "b"],
                    "judge": "j",
                    "final": "f",
                    "temperature": 0.5,
                    "max_tokens": 100,
                }
            },
        },
    }
    ollama, gateway, search, fusion = build_settings(config)
    assert isinstance(ollama, OllamaConfig)
    assert isinstance(gateway, GatewayConfig)
    assert isinstance(search, SearchConfig)
    assert isinstance(fusion, FusionConfig)
    assert fusion.presets["test"].panel == ["a", "b"]


def test_search_provider_validation(tmp_path: Path, env_cleanup: Iterator[None]) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(
        """
search:
  provider: unknown
"""
    )
    with pytest.raises(ValueError):
        build_settings(load_config(config_path))


def test_default_presets_structure() -> None:
    presets = _default_presets()
    assert "general-high" in presets
    assert "general-budget" in presets
    assert all("panel" in p and "judge" in p and "final" in p for p in presets.values())


def test_resolve_env_nested() -> None:
    os.environ["NESTED_A"] = "a"
    os.environ["NESTED_B"] = "b"
    assert _resolve_env(["${NESTED_A}", {"key": "${NESTED_B}"}]) == ["a", {"key": "b"}]
    del os.environ["NESTED_A"]
    del os.environ["NESTED_B"]


def test_build_settings_without_config() -> None:
    ollama, gateway, search, fusion = build_settings()
    assert ollama.base_url == "http://localhost:11434/v1"
    assert gateway.host == "0.0.0.0"
    assert search.provider == "brave"
    assert fusion.default_preset == "general-high"


def test_env_file_path_can_be_disabled() -> None:
    from ollama_fusion_gateway.config import _env_file_path

    original = os.environ.get("OLLAMA_FUSION_ENV_FILE")
    try:
        os.environ["OLLAMA_FUSION_ENV_FILE"] = ""
        assert _env_file_path() is None
        os.environ["OLLAMA_FUSION_ENV_FILE"] = "/nonexistent/demo.env"
        assert _env_file_path() == "/nonexistent/demo.env"
    finally:
        if original is None:
            os.environ.pop("OLLAMA_FUSION_ENV_FILE", None)
        else:
            os.environ["OLLAMA_FUSION_ENV_FILE"] = original
