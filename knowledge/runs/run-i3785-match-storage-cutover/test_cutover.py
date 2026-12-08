"""Regression tests for the cutover gates on disposable copies."""

from __future__ import annotations

import shutil
import stat
import subprocess
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene
from tests.unit.tennis_scene.test_match_manifest import (
    reconstructed_match as reconstructed_match,
)


@pytest.fixture
def cutover(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    return import_module("cutover")


@pytest.fixture
def stage2_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reconstructed_match: MatchLayout,
    cutover: ModuleType,
) -> tuple[Path, Path]:
    match = cutover.MATCH.with_name(reconstructed_match.match_id)
    monkeypatch.setattr(cutover, "MATCH", match)
    raw_file = Path("raw/fixture.mp4")
    payload = reconstructed_match.root / raw_file
    payload.parent.mkdir()
    payload.write_bytes(b"valid")
    generate_match_manifest(reconstructed_match.root)
    d, e = (cutover.Volume(name, tmp_path / name, tmp_path) for name in ("D", "E"))
    for volume in d, e:
        shutil.copytree(reconstructed_match.root, volume.root / match)
    obsolete = cutover.RAW / "original.mp4"
    monkeypatch.setattr(cutover, "STAGE2_D_FILES", {cutover.RAW: 1})
    monkeypatch.setattr(cutover, "STAGE2_E_FILES", {cutover.RAW: 1})
    for volume in d, e:
        target = volume.root / obsolete
        target.parent.mkdir(parents=True)
        target.write_bytes(b"recovery source")
    benchmark_link = d.root / cutover.BENCHMARKS
    benchmark_link.parent.mkdir(parents=True)
    benchmark_target = e.root / cutover.BENCHMARKS
    benchmark_target.mkdir(parents=True)
    benchmark_link.symlink_to(benchmark_target)
    monkeypatch.setattr(cutover, "require_reader_cutover", lambda *args: None)
    monkeypatch.setattr(cutover, "reader_findings", lambda *args: [])
    return d.root, e.root


@pytest.mark.parametrize("damaged", ["D", "E"])
def test_apply_rejects_changed_match_bytes_before_unlinking(
    tmp_path: Path, cutover: ModuleType, stage2_layout: tuple[Path, Path], damaged: str
) -> None:
    d_root, e_root = stage2_layout
    d = cutover.Volume("D", d_root, tmp_path)
    e = cutover.Volume("E", e_root, tmp_path)
    with cutover.verified_mirror(d, e):
        pass
    volume = d if damaged == "D" else e
    (volume.root / cutover.MATCH / "raw/fixture.mp4").write_bytes(b"BAD!!")
    for name in ("manifest.json", "SHA256SUMS"):
        assert (d.root / cutover.MATCH / name).read_bytes() == (
            e.root / cutover.MATCH / name
        ).read_bytes()
    with pytest.raises(ValueError, match=f"{damaged} の試合.*SHA256SUMS"):
        cutover.stage2(tmp_path, d, e, apply=True, merged_commit=None)
    assert (d.root / cutover.BENCHMARKS).is_symlink()
    for volume in d, e:
        assert (volume.root / cutover.RAW / "original.mp4").read_bytes() == b"recovery source"


def test_stage2_removes_readonly_directories_and_preserves_hardlink_mode(
    tmp_path: Path,
    cutover: ModuleType,
    stage2_layout: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    d_root, e_root = stage2_layout
    d = cutover.Volume("D", d_root, tmp_path)
    e = cutover.Volume("E", e_root, tmp_path)
    published = cutover.BENCHMARKS / "multiview-v1"
    subtree = e.root / published / "scenes"
    subtree.mkdir(parents=True)
    retained = e.root / cutover.MATCH / "raw/fixture.mp4"
    retained.chmod(0o440)
    old_link = subtree / "manifest.json"
    old_link.hardlink_to(retained)
    assert old_link.samefile(retained)
    assert retained.stat().st_nlink == 2
    readonly = (e.root / cutover.BENCHMARKS, subtree.parent, subtree)
    for directory in readonly:
        directory.chmod(0o555)
    monkeypatch.setattr(cutover, "STAGE2_E_FILES", {cutover.RAW: 1, published: 1})

    cutover.stage2(tmp_path, d, e, apply=False, merged_commit=None)
    output = capsys.readouterr().out
    assert f"DELETE E: {published} [1 files, dirs_without_owner_write=2]" in output
    assert f"RMDIR E: {cutover.BENCHMARKS} [dirs_without_owner_write=1]" in output
    assert all(stat.S_IMODE(directory.stat().st_mode) == 0o555 for directory in readonly)
    assert old_link.samefile(retained)

    cutover.stage2(tmp_path, d, e, apply=True, merged_commit=None)
    for volume in d, e:
        assert {child.name for child in (volume.root / cutover.MULTIVIEW).iterdir()} == {"matches"}
    assert stat.S_IMODE(retained.stat().st_mode) == 0o440
    assert retained.stat().st_nlink == 1
    assert retained.read_bytes() == b"valid"
    with cutover.verified_mirror(d, e):
        pass


@pytest.mark.parametrize("service_state, status", [("active", 1), ("inactive", 0)])
def test_documented_premerge_timer_gate(service_state: str, status: int) -> None:
    document = (Path(__file__).parent / "README.md").read_text()
    command = document.split("マージ前に日次cycleを停止", 1)[1].split("```bash\n", 1)[1].split("```", 1)[0]
    result = subprocess.run(
        ["bash", "-c", """systemctl() {
          case "$*" in
            '--user stop tennis-lab-storage-tier.timer') timer_state=inactive; echo stopped ;;
            '--user show --property=ActiveState --value tennis-lab-storage-tier.timer') echo "$timer_state" ;;
            *tennis-lab-storage-tier.service) echo "$SERVICE_STATE" ;;
            *) return 2 ;;
          esac
        }
        timer_state=active
        SERVICE_STATE=$1
        """ + command, "test", service_state],
        check=False, text=True, capture_output=True,
    )
    assert result.returncode == status
    assert result.stdout == "stopped\n"
