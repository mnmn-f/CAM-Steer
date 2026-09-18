"""Single-layer, last-prefill-token integration with Hugging Face models."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch import nn

from .core import CAMSteer


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve the decoder block list for Qwen, Llama, and Gemma causal LMs."""

    candidates = (
        ("model", "layers"),
        ("model", "model", "layers"),
        ("language_model", "model", "layers"),
    )
    for path in candidates:
        value: Any = model
        try:
            for name in path:
                value = getattr(value, name)
        except AttributeError:
            continue
        if isinstance(value, nn.ModuleList):
            return value
    raise ValueError("cannot locate decoder layers; add the model architecture to decoder_layers()")


def last_non_padding_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence]")
    if not torch.all(attention_mask.sum(dim=-1) > 0):
        raise ValueError("every prompt must contain at least one non-padding token")
    indices = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    masked = torch.where(attention_mask.bool(), indices.unsqueeze(0), -1)
    return masked.max(dim=-1).values.long()


class SameLayerSteeringHook:
    """Apply CAM-Steer exactly once at the bank layer during prompt prefill."""

    def __init__(self, model: nn.Module, controller: CAMSteer, layer: int) -> None:
        if layer != controller.layer:
            raise ValueError(
                f"same-layer contract violated: bank layer={controller.layer}, hook layer={layer}"
            )
        layers = decoder_layers(model)
        if layer >= len(layers):
            raise ValueError(f"layer {layer} is outside a {len(layers)}-layer model")
        self.controller = controller
        self.layer = layer
        self._positions: torch.Tensor | None = None
        self._applied = False
        self.last_diagnostics: dict[str, torch.Tensor] | None = None
        self._handle = layers[layer].register_forward_hook(self._hook)

    @contextmanager
    def steering_session(self, attention_mask: torch.Tensor) -> Iterator[None]:
        if self._positions is not None:
            raise RuntimeError("nested steering sessions are not supported")
        self._positions = last_non_padding_positions(attention_mask).detach()
        self._applied = False
        self.last_diagnostics = None
        try:
            yield
        finally:
            self._positions = None
            self._applied = False

    def _hook(self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        if self._positions is None or self._applied:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError("decoder layer output must contain [batch, sequence, hidden] tensor")
        if hidden.shape[0] != self._positions.numel():
            raise ValueError("prefill batch size does not match the steering session")
        positions = self._positions.to(hidden.device)
        if int(positions.max()) >= hidden.shape[1]:
            raise ValueError("recorded prompt position is outside the current prefill sequence")
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        selected = hidden[rows, positions]
        result = self.controller(selected)
        updated = hidden.clone()
        updated[rows, positions] = result.hidden
        self._applied = True
        self.last_diagnostics = {
            "risk": result.risk.detach().cpu(),
            "margin": result.margin.detach().cpu(),
            "angle": result.angle.detach().cpu(),
            "active": result.active.detach().cpu(),
        }
        if isinstance(output, tuple):
            return (updated, *output[1:])
        return updated

    def close(self) -> None:
        self._handle.remove()

    def __enter__(self) -> "SameLayerSteeringHook":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

