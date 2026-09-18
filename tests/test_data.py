import pytest

from cam_steer.data import explicit_row_ids


def test_explicit_row_ids_require_unique_nonempty_values() -> None:
    assert explicit_row_ids([{"row_id": "a"}, {"row_id": "b"}], "rows") == {"a", "b"}
    with pytest.raises(ValueError, match="missing"):
        explicit_row_ids([{}], "rows")
    with pytest.raises(ValueError, match="duplicate"):
        explicit_row_ids([{"row_id": "a"}, {"row_id": "a"}], "rows")
