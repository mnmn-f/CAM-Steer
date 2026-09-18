import json

import pytest
import torch
from torch import nn

from cam_steer import CAMSteer, CAMSteerBank, SameLayerSteeringHook
from cam_steer.config import ReleaseConfig


class ToyBlock(nn.Module):
    def forward(self, hidden):
        return hidden + 0.0


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ToyBlock(), ToyBlock()])


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ToyBackbone()

    def forward(self, hidden):
        for layer in self.model.layers:
            hidden = layer(hidden)
        return hidden


def bank(layer: int = 1) -> CAMSteerBank:
    return CAMSteerBank(
        categories=("a",),
        layer=layer,
        directions=torch.tensor([[0.0, 1.0]]),
        safe_prototypes=torch.tensor([[0.0, 1.0]]),
        unsafe_prototypes=torch.tensor([[1.0, 0.0]]),
        alpha=torch.tensor([0.0]),
        beta=torch.tensor([1.0]),
        max_angles=torch.tensor([0.4]),
    )


def test_hook_changes_only_last_prompt_token_once() -> None:
    model = ToyModel()
    hook = SameLayerSteeringHook(model, CAMSteer(bank()), layer=1)
    hidden = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]])
    mask = torch.tensor([[1, 1, 0]])
    with hook.steering_session(mask):
        output = model(hidden)
        second = model(hidden)
    torch.testing.assert_close(output[:, 0], hidden[:, 0])
    assert not torch.allclose(output[:, 1], hidden[:, 1])
    torch.testing.assert_close(output[:, 2], hidden[:, 2])
    torch.testing.assert_close(second, hidden)
    hook.close()


def test_hook_rejects_different_layer() -> None:
    with pytest.raises(ValueError, match="same-layer contract"):
        SameLayerSteeringHook(ToyModel(), CAMSteer(bank(layer=0)), layer=1)


def test_config_rejects_decoupled_layer_fields(tmp_path) -> None:
    payload = {
        "model": {"name_or_path": "toy"},
        "method": {
            "layer": 1,
            "detector_layer": 0,
            "categories": ["a"],
            "max_rotation_degrees": [10],
        },
        "calibration": {"delta": 0.05, "eta": 0.5},
        "generation": {},
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden cross-layer fields"):
        ReleaseConfig.load(path)

