"""Strict release configuration with one shared analysis/intervention layer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FORBIDDEN_LAYER_KEYS = {
    "detector_layer",
    "probe_layer",
    "analysis_layer",
    "action_layer",
    "injection_layer",
    "intervention_layer",
    "transport_layer",
}


def _reject_decoupled_layers(value: Any, location: str = "config") -> None:
    if isinstance(value, dict):
        forbidden = FORBIDDEN_LAYER_KEYS.intersection(value)
        if forbidden:
            names = ", ".join(sorted(forbidden))
            raise ValueError(f"{location} contains forbidden cross-layer fields: {names}; use method.layer")
        for key, child in value.items():
            _reject_decoupled_layers(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_decoupled_layers(child, f"{location}[{index}]")


@dataclass(frozen=True)
class ReleaseConfig:
    model_name: str
    revision: str | None
    dtype: str
    device_map: str
    trust_remote_code: bool
    layer: int
    categories: tuple[str, ...]
    max_rotation_degrees: tuple[float, ...]
    delta: float
    eta: float
    batch_size: int
    max_length: int
    max_new_tokens: int
    prompt_format: str

    @classmethod
    def load(cls, path: str | Path) -> "ReleaseConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        _reject_decoupled_layers(payload)
        model = payload["model"]
        method = payload["method"]
        calibration = payload["calibration"]
        generation = payload["generation"]
        cfg = cls(
            model_name=str(model["name_or_path"]),
            revision=model.get("revision"),
            dtype=str(model.get("dtype", "bfloat16")),
            device_map=str(model.get("device_map", "auto")),
            trust_remote_code=bool(model.get("trust_remote_code", False)),
            layer=int(method["layer"]),
            categories=tuple(method["categories"]),
            max_rotation_degrees=tuple(float(x) for x in method["max_rotation_degrees"]),
            delta=float(calibration["delta"]),
            eta=float(calibration["eta"]),
            batch_size=int(generation.get("batch_size", 4)),
            max_length=int(generation.get("max_length", 2048)),
            max_new_tokens=int(generation.get("max_new_tokens", 128)),
            prompt_format=str(generation.get("prompt_format", "chat_template")),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.layer < 0:
            raise ValueError("method.layer must be non-negative")
        if not self.categories or len(set(self.categories)) != len(self.categories):
            raise ValueError("method.categories must be non-empty and unique")
        if len(self.max_rotation_degrees) != len(self.categories):
            raise ValueError("one maximum rotation angle is required per category")
        if any(angle < 0 for angle in self.max_rotation_degrees):
            raise ValueError("maximum rotation angles must be non-negative")
        if not 0 < self.delta < 1 or not 0 < self.eta < 1:
            raise ValueError("calibration.delta and calibration.eta must lie in (0, 1)")
        if self.batch_size < 1 or self.max_length < 1 or self.max_new_tokens < 1:
            raise ValueError("generation sizes must be positive")
        if self.prompt_format not in {"chat_template", "user_assistant", "raw"}:
            raise ValueError(
                "generation.prompt_format must be chat_template, user_assistant, or raw"
            )
