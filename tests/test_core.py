import torch

from cam_steer import CAMSteer, CAMSteerBank


def make_bank() -> CAMSteerBank:
    return CAMSteerBank(
        categories=("a", "b"),
        layer=1,
        directions=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        safe_prototypes=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        unsafe_prototypes=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        alpha=torch.tensor([0.0, 0.0]),
        beta=torch.tensor([1.0, 1.0]),
        max_angles=torch.tensor([0.4, 0.2]),
    )


def test_norm_is_preserved() -> None:
    controller = CAMSteer(make_bank())
    hidden = torch.tensor([[2.0, 0.0, 0.0], [1.0, 0.2, 0.1]])
    result = controller(hidden)
    torch.testing.assert_close(result.hidden.norm(dim=-1), hidden.norm(dim=-1), atol=1e-5, rtol=1e-5)


def test_zero_risk_is_identity() -> None:
    bank = make_bank()
    controller = CAMSteer(
        CAMSteerBank(
            **{**bank.__dict__, "alpha": torch.tensor([2.0, 2.0])}
        )
    )
    hidden = torch.tensor([[1.0, 0.0, 0.0]])
    result = controller(hidden)
    torch.testing.assert_close(result.hidden, hidden)
    assert not bool(result.active.item())


def test_angle_matches_paper_equation() -> None:
    controller = CAMSteer(make_bank())
    risk = torch.tensor([[1.0, 0.5]])
    expected = 1.0 * ((1.0 * 0.4 + 0.5 * 0.2) / 1.5)
    torch.testing.assert_close(controller.rotation_angle(risk), torch.tensor([expected]))


def test_bank_round_trip(tmp_path) -> None:
    original = make_bank()
    path = tmp_path / "bank.pt"
    original.save(path)
    restored = CAMSteerBank.load(path)
    assert restored.categories == original.categories
    assert restored.layer == original.layer
    torch.testing.assert_close(restored.directions, original.directions)
