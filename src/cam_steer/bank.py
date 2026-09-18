"""Serializable same-layer direction, prototype, and calibration bank."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


FORMAT_VERSION = 1


@dataclass(frozen=True)
class CAMSteerBank:
    """All frozen quantities required by CAM-Steer at one transformer layer."""

    categories: tuple[str, ...]
    layer: int
    directions: torch.Tensor
    safe_prototypes: torch.Tensor
    unsafe_prototypes: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    max_angles: torch.Tensor
    model_name: str = ""
    model_revision: str | None = None

    def validate(self) -> None:
        if not self.categories:
            raise ValueError("categories must be non-empty")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be unique")
        if self.layer < 0:
            raise ValueError("layer must be non-negative")
        k = len(self.categories)
        if self.directions.ndim != 2 or self.directions.shape[0] != k:
            raise ValueError("directions must have shape [K, D]")
        expected = self.directions.shape
        if self.safe_prototypes.shape != expected or self.unsafe_prototypes.shape != expected:
            raise ValueError("safe and unsafe prototypes must have shape [K, D]")
        for name, value in (
            ("alpha", self.alpha),
            ("beta", self.beta),
            ("max_angles", self.max_angles),
        ):
            if value.shape != (k,):
                raise ValueError(f"{name} must have shape [K]")
        tensors = (
            self.directions,
            self.safe_prototypes,
            self.unsafe_prototypes,
            self.alpha,
            self.beta,
            self.max_angles,
        )
        if not all(torch.isfinite(value.float()).all() for value in tensors):
            raise ValueError("bank contains non-finite values")
        if not torch.all(self.beta > 0):
            raise ValueError("all beta values must be positive")
        if not torch.all(self.max_angles >= 0):
            raise ValueError("all maximum angles must be non-negative")

    @property
    def hidden_size(self) -> int:
        return int(self.directions.shape[1])

    def to(self, device: torch.device | str) -> "CAMSteerBank":
        return CAMSteerBank(
            categories=self.categories,
            layer=self.layer,
            directions=self.directions.to(device),
            safe_prototypes=self.safe_prototypes.to(device),
            unsafe_prototypes=self.unsafe_prototypes.to(device),
            alpha=self.alpha.to(device),
            beta=self.beta.to(device),
            max_angles=self.max_angles.to(device),
            model_name=self.model_name,
            model_revision=self.model_revision,
        )

    def as_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "format_version": FORMAT_VERSION,
            "method": "CAM-Steer",
            "same_layer_detection_and_intervention": True,
            "categories": list(self.categories),
            "layer": self.layer,
            "directions": self.directions.detach().cpu(),
            "safe_prototypes": self.safe_prototypes.detach().cpu(),
            "unsafe_prototypes": self.unsafe_prototypes.detach().cpu(),
            "alpha": self.alpha.detach().cpu(),
            "beta": self.beta.detach().cpu(),
            "max_angles": self.max_angles.detach().cpu(),
            "model_name": self.model_name,
            "model_revision": self.model_revision,
        }

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.as_payload(), output)

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "CAMSteerBank":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported bank format: {payload.get('format_version')}")
        if payload.get("same_layer_detection_and_intervention") is not True:
            raise ValueError("bank does not declare the same-layer runtime contract")
        bank = cls(
            categories=tuple(payload["categories"]),
            layer=int(payload["layer"]),
            directions=payload["directions"].float(),
            safe_prototypes=payload["safe_prototypes"].float(),
            unsafe_prototypes=payload["unsafe_prototypes"].float(),
            alpha=payload["alpha"].float(),
            beta=payload["beta"].float(),
            max_angles=payload["max_angles"].float(),
            model_name=str(payload.get("model_name", "")),
            model_revision=payload.get("model_revision"),
        )
        bank.validate()
        return bank
