"""Paper-faithful CAM-Steer geometry.

Risk estimation, tangent composition, and spherical injection all consume the
same hidden state.  There is intentionally no cross-layer transport path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .bank import CAMSteerBank


def normalize(value: torch.Tensor, eps: float) -> torch.Tensor:
    norm = value.norm(dim=-1, keepdim=True)
    return torch.where(norm > eps, value / norm.clamp_min(eps), torch.zeros_like(value))


@dataclass(frozen=True)
class CAMSteerOutput:
    hidden: torch.Tensor
    risk: torch.Tensor
    margin: torch.Tensor
    category_tangents: torch.Tensor
    direction: torch.Tensor
    angle: torch.Tensor
    active: torch.Tensor


class CAMSteer(nn.Module):
    """Category-adaptive risk estimation and norm-preserving spherical steering."""

    def __init__(self, bank: CAMSteerBank, eps: float = 1.0e-8) -> None:
        super().__init__()
        bank.validate()
        self.categories = bank.categories
        self.layer = bank.layer
        self.eps = float(eps)
        self.register_buffer("directions", bank.directions.float())
        self.register_buffer("safe_prototypes", normalize(bank.safe_prototypes.float(), self.eps))
        self.register_buffer("unsafe_prototypes", normalize(bank.unsafe_prototypes.float(), self.eps))
        self.register_buffer("alpha", bank.alpha.float())
        self.register_buffer("beta", bank.beta.float())
        self.register_buffer("max_angles", bank.max_angles.float())

    def category_risk(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_f = hidden.float()
        z = normalize(hidden_f, self.eps)
        unsafe_similarity = z @ self.unsafe_prototypes.to(z).T
        safe_similarity = z @ self.safe_prototypes.to(z).T
        margin = unsafe_similarity - safe_similarity
        risk = ((margin - self.alpha.to(z)) / self.beta.to(z)).clamp(0.0, 1.0)
        return risk, margin

    def compose(
        self, hidden: torch.Tensor, risk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = normalize(hidden.float(), self.eps)
        directions = self.directions.to(z)
        radial = torch.einsum("bd,kd->bk", z, directions)
        tangent_raw = directions.unsqueeze(0) - radial.unsqueeze(-1) * z.unsqueeze(1)
        tangents = normalize(tangent_raw, self.eps)
        combined = (risk.unsqueeze(-1) * tangents).sum(dim=1)
        direction = normalize(combined, self.eps)
        return direction, tangents

    def rotation_angle(self, risk: torch.Tensor) -> torch.Tensor:
        total = risk.sum(dim=-1)
        weighted_budget = (risk * self.max_angles.to(risk)).sum(dim=-1) / total.clamp_min(
            self.eps
        )
        angle = risk.max(dim=-1).values * weighted_budget
        return torch.where(total > self.eps, angle, torch.zeros_like(angle))

    def forward(self, hidden: torch.Tensor) -> CAMSteerOutput:
        if hidden.ndim != 2:
            raise ValueError("CAMSteer expects hidden states with shape [batch, hidden_size]")
        if hidden.shape[-1] != self.directions.shape[-1]:
            raise ValueError("hidden size does not match the bank")

        original_dtype = hidden.dtype
        hidden_f = hidden.float()
        radius = hidden_f.norm(dim=-1, keepdim=True)
        z = normalize(hidden_f, self.eps)
        risk, margin = self.category_risk(hidden_f)
        direction, tangents = self.compose(hidden_f, risk)
        angle = self.rotation_angle(risk)
        active = (
            (radius.squeeze(-1) > self.eps)
            & (direction.norm(dim=-1) > self.eps)
            & (angle > self.eps)
        )
        rotated = radius * (
            torch.cos(angle).unsqueeze(-1) * z
            + torch.sin(angle).unsqueeze(-1) * direction
        )
        steered = torch.where(active.unsqueeze(-1), rotated, hidden_f).to(original_dtype)
        return CAMSteerOutput(
            hidden=steered,
            risk=risk,
            margin=margin,
            category_tangents=tangents,
            direction=direction,
            angle=angle,
            active=active,
        )
