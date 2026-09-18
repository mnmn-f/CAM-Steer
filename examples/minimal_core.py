"""Run the geometry without downloading a language model."""

import torch

from cam_steer import CAMSteer, CAMSteerBank


bank = CAMSteerBank(
    categories=("category_a", "category_b"),
    layer=3,
    directions=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    safe_prototypes=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    unsafe_prototypes=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    alpha=torch.tensor([0.0, 0.0]),
    beta=torch.tensor([1.0, 1.0]),
    max_angles=torch.tensor([0.4, 0.2]),
)

hidden = torch.tensor([[1.0, 0.0, 0.0]])
result = CAMSteer(bank)(hidden)
print("risk:", result.risk)
print("angle:", result.angle)
print("norm before/after:", hidden.norm(dim=-1), result.hidden.norm(dim=-1))

