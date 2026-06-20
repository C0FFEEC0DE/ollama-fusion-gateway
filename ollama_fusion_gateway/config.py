"""Configuration loading for Ollama Fusion Gateway."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    timeout: float = 120.0
    max_concurrent_requests: int = 10


class GatewayConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    auth_token: str | None = None


class SearchConfig(BaseModel):
    provider: str = "brave"
    api_key: str | None = None
    max_results: int = 5
    base_url: str | None = None  # used for searxng

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        allowed = {"brave", "serper", "searxng"}
        if value not in allowed:
            raise ValueError(f"search.provider must be one of {allowed}")
        return value


class FusionPreset(BaseModel):
    description: str = ""
    panel: list[str]
    judge: str
    final: str
    temperature: float | None = None
    max_tokens: int | None = None


class FusionConfig(BaseModel):
    default_preset: str = "general-high"
    max_tool_calls: int = 4
    tool_use: bool = True
    presets: dict[str, FusionPreset] = Field(default_factory=dict)


def _env_file_path() -> str | None:
    """Return the dotenv file path to load.

    Allows tests to opt out of loading the project .env by setting
    OLLAMA_FUSION_ENV_FILE to an empty value or a non-existent path.
    """
    explicit = os.getenv("OLLAMA_FUSION_ENV_FILE")
    if explicit is not None:
        return explicit if explicit else None
    return ".env"


class Settings(BaseSettings):
    """Environment-aware settings."""

    model_config = SettingsConfigDict(
        env_prefix="",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # All fields are optional: we apply defaults in load_config(), so we can tell
    # whether a value was explicitly provided by an env var / .env file or should
    # fall back to the config.yaml / hard-coded default.
    ollama_base_url: str | None = None
    ollama_api_key: str | None = None
    ollama_timeout: float | None = None
    ollama_max_concurrent_requests: int | None = None

    gateway_host: str | None = None
    gateway_port: int | None = None
    gateway_auth_token: str | None = None

    search_provider: str | None = None
    search_api_key: str | None = None
    search_max_results: int | None = None
    search_base_url: str | None = None

    fusion_default_preset: str | None = None
    fusion_max_tool_calls: int | None = None
    fusion_tool_use: bool | None = None


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def _resolve_env(value: Any) -> Any:
    """Recursively resolve ${VAR} placeholders in strings."""
    if isinstance(value, str):
        if value.startswith("${") and value.endswith("}"):
            var_name = value[2:-1]
            default = None
            if ":-" in var_name:
                var_name, default = var_name.split(":-", 1)
            return os.environ.get(var_name, default)
        return value
    if isinstance(value, dict):
        return {k: _resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    return value


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load merged configuration from config.yaml and environment variables.

    Priority: environment variables > config.yaml > defaults.
    """
    if path is None:
        path = DEFAULT_CONFIG_PATH
    if isinstance(path, str):
        path = Path(path)

    env = Settings(_env_file=_env_file_path())  # type: ignore[call-arg]
    raw = _load_yaml(path)
    raw = _resolve_env(raw)

    # Map environment variable names to the corresponding Settings fields. This
    # works for both shell exports and variables loaded from a .env file by
    # Pydantic Settings (which do not populate os.environ).
    _settings_fields: dict[str, Any] = {
        "OLLAMA_BASE_URL": env.ollama_base_url,
        "OLLAMA_API_KEY": env.ollama_api_key,
        "OLLAMA_TIMEOUT": env.ollama_timeout,
        "OLLAMA_MAX_CONCURRENT_REQUESTS": env.ollama_max_concurrent_requests,
        "GATEWAY_HOST": env.gateway_host,
        "GATEWAY_PORT": env.gateway_port,
        "GATEWAY_AUTH_TOKEN": env.gateway_auth_token,
        "SEARCH_PROVIDER": env.search_provider,
        "SEARCH_API_KEY": env.search_api_key,
        "SEARCH_MAX_RESULTS": env.search_max_results,
        "SEARCH_BASE_URL": env.search_base_url,
    }

    def _env(name: str) -> Any:
        """Return env var value from Settings or explicit os.environ."""
        return _settings_fields.get(name)

    def _pick_env(env_name: str, yaml_value: Any, default: Any = None) -> Any:
        """Priority: explicit env value > yaml value > default."""
        env_value = _env(env_name)
        if env_value is not None:
            return env_value
        if yaml_value is not None:
            return yaml_value
        return default

    # Priority: environment variables > config.yaml > defaults.
    config: dict[str, Any] = {
        "ollama": {
            "base_url": _pick_env(
                "OLLAMA_BASE_URL",
                raw.get("ollama", {}).get("base_url"),
                "http://localhost:11434/v1",
            ),
            "api_key": _pick_env("OLLAMA_API_KEY", raw.get("ollama", {}).get("api_key")),
            "timeout": _pick_env("OLLAMA_TIMEOUT", raw.get("ollama", {}).get("timeout"), 120.0),
            "max_concurrent_requests": _pick_env(
                "OLLAMA_MAX_CONCURRENT_REQUESTS",
                raw.get("ollama", {}).get("max_concurrent_requests"),
                10,
            ),
        },
        "gateway": {
            "host": _pick_env("GATEWAY_HOST", raw.get("gateway", {}).get("host"), "0.0.0.0"),
            "port": _pick_env("GATEWAY_PORT", raw.get("gateway", {}).get("port"), 8000),
            "auth_token": _pick_env("GATEWAY_AUTH_TOKEN", raw.get("gateway", {}).get("auth_token")),
        },
        "search": {
            "provider": _pick_env(
                "SEARCH_PROVIDER", raw.get("search", {}).get("provider"), "brave"
            ),
            "api_key": _pick_env("SEARCH_API_KEY", raw.get("search", {}).get("api_key")),
            "max_results": _pick_env(
                "SEARCH_MAX_RESULTS", raw.get("search", {}).get("max_results"), 5
            ),
            "base_url": _pick_env("SEARCH_BASE_URL", raw.get("search", {}).get("base_url")),
        },
        "fusion": raw.get("fusion", {}),
    }

    # Ensure we always have default presets if none provided.
    fusion_cfg = config["fusion"]
    if not fusion_cfg.get("presets"):
        fusion_cfg["presets"] = _default_presets()
    if "default_preset" not in fusion_cfg:
        fusion_cfg["default_preset"] = env.fusion_default_preset or "general-high"
    if "max_tool_calls" not in fusion_cfg:
        fusion_cfg["max_tool_calls"] = env.fusion_max_tool_calls or 4
    if "tool_use" not in fusion_cfg:
        fusion_cfg["tool_use"] = env.fusion_tool_use if env.fusion_tool_use is not None else True

    return config


def _default_presets() -> dict[str, Any]:
    return {
        "general-high": {
            "description": "Quality panel with strong models",
            "panel": ["qwen3:32b", "llama3.3:70b", "gemma3:27b"],
            "judge": "qwen3:32b",
            "final": "qwen3:32b",
            "temperature": 0.7,
            "max_tokens": 4096,
        },
        "general-budget": {
            "description": "Cheaper panel, still decent",
            "panel": ["qwen3:8b", "gemma3:4b", "phi4:14b"],
            "judge": "qwen3:8b",
            "final": "qwen3:8b",
            "temperature": 0.7,
            "max_tokens": 4096,
        },
    }


def build_settings(
    config: dict[str, Any] | None = None,
) -> tuple[OllamaConfig, GatewayConfig, SearchConfig, FusionConfig]:
    """Build typed config objects from merged config dict."""
    if config is None:
        config = load_config()

    ollama = OllamaConfig(**config["ollama"])
    gateway = GatewayConfig(**config["gateway"])
    search = SearchConfig(**config["search"])
    fusion = FusionConfig(**config["fusion"])
    return ollama, gateway, search, fusion
