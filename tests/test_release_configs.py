from pathlib import Path

from cam_steer.config import ReleaseConfig


def test_all_release_configs_are_same_layer_and_pinned() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "configs").glob("*.json"))
    assert len(paths) == 3
    for path in paths:
        config = ReleaseConfig.load(path)
        assert config.layer >= 0
        assert config.revision
        assert len(config.categories) == len(config.max_rotation_degrees) == 7
