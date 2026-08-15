"""Fast checks for the reporting-only capacity figure correction."""

from scripts.fix_architecture_capacity_figure import _sha256


def test_sha256_is_stable(tmp_path) -> None:
    path = tmp_path / "input.csv"
    path.write_bytes(b"frozen\n")
    assert _sha256(path) == _sha256(path)
