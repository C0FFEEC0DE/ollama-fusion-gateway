"""Preset manager for Fusion panels."""

from __future__ import annotations

from typing import Any

from ..config import FusionConfig, FusionPreset


class PresetManager:
    def __init__(self, config: FusionConfig) -> None:
        self.config = config

    @property
    def default_preset(self) -> str:
        return self.config.default_preset

    def get(self, name: str | None = None) -> FusionPreset:
        name = name or self.config.default_preset
        if name not in self.config.presets:
            raise ValueError(f"Unknown Fusion preset: {name}")
        return self.config.presets[name]

    def list(self) -> dict[str, dict[str, Any]]:
        """Return presets as serializable metadata."""
        return {
            name: {
                "description": preset.description,
                "panel": preset.panel,
                "judge": preset.judge,
                "final": preset.final,
                "temperature": preset.temperature,
                "max_tokens": preset.max_tokens,
            }
            for name, preset in self.config.presets.items()
        }
