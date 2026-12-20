"""An immutable canonical source supplies a verified independent root-filesystem copy."""
import json

import pytest

from tests.support.tasks.ball_detection.desktop_hot_dataset import copying as copying


@pytest.mark.parametrize("alias", [False, True])
def test_destination_on_canonical_volume_or_alias_is_rejected(copying, alias):
    module, source, hot, report = copying
    target = source.parent / "wrong"
    if alias:
        hot.symlink_to(target, target_is_directory=True)
        target = hot
    with pytest.raises(ValueError, match="real directory outside"):
        module.copy_hot(source, target, report)
    assert not report.exists()


def test_unexpected_destination_file_prevents_acceptance(copying):
    module, source, hot, report = copying
    hot.mkdir()
    (hot / "unexpected.bin").write_bytes(b"untracked")
    with pytest.raises(ValueError, match="Unexpected hot dataset files"):
        module.copy_hot(source, hot, report)
    assert not json.loads(report.read_text())["complete"]


def test_nested_alias_cannot_write_into_the_canonical_dataset(copying):
    module, source, hot, report = copying
    hot.mkdir()
    (hot / "videos").symlink_to(source / "videos", target_is_directory=True)
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="parent escaped"):
        module.copy_hot(source, hot, report)
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()} == before


def test_disk_guard_stops_before_copying_payloads(copying, monkeypatch):
    module, source, hot, report = copying
    monkeypatch.setattr(module, "d_drive_available", lambda: 10 * 1024**3 - 1)
    with pytest.raises(OSError, match="Insufficient D:/E:"):
        module.copy_hot(source, hot, report)
    assert list(hot.iterdir()) == []
