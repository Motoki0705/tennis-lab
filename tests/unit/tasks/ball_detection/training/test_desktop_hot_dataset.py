"""An immutable canonical source supplies a verified independent root-filesystem copy."""
import json
import os

import pytest

from tests.support.tasks.ball_detection.desktop_hot_dataset import copying as copying


def test_copy_is_independent_verified_and_reuses_only_valid_completed_files(copying):
    module, source, hot, report = copying
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    first = module.copy_hot(source, hot, report)
    assert first["complete"] and first["all_sha256_verified"] and first["independent_copy"]
    assert first["verified_files"] == first["copied_files"] == 2
    assert first["copied_bytes"] == first["verified_bytes"] == 29
    for name, value in original.items():
        assert (hot / name).read_bytes() == (source / name).read_bytes() == value
        assert not os.path.samefile(source / name, hot / name)
        assert (hot / name).stat().st_nlink == 1
    second = module.copy_hot(source, hot, report)
    assert second["reused_files"] == 2 and second["copied_files"] == second["copied_bytes"] == 0


def test_corrupt_copied_bytes_do_not_publish_a_complete_payload(copying, monkeypatch):
    module, source, hot, report = copying
    original = module.shutil.copyfile

    def corrupt(before, after):
        original(before, after)
        if before.name == "index.npz":
            after.write_bytes(b"corrupted index!")

    monkeypatch.setattr(module.shutil, "copyfile", corrupt)
    with pytest.raises(ValueError, match="Copied payload differs"):
        module.copy_hot(source, hot, report)
    assert not json.loads(report.read_text())["complete"]
    assert not (hot / "index.npz").exists()
    assert (source / "index.npz").read_bytes() == b"asymmetric index"


def test_wrong_existing_destination_is_preserved_and_rejected(copying):
    module, source, hot, report = copying
    hot.mkdir()
    (hot / "index.npz").write_bytes(b"do not overwrite")
    with pytest.raises(ValueError, match="Copied payload differs"):
        module.copy_hot(source, hot, report)
    assert (hot / "index.npz").read_bytes() == b"do not overwrite"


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
