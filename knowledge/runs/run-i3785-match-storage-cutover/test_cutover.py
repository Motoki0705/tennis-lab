"""Regression tests for the cutover gates on disposable copies."""

from __future__ import annotations

import shutil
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


@pytest.mark.parametrize("damaged", ["D", "E"])
def test_apply_rejects_changed_match_bytes_before_unlinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reconstructed_match: MatchLayout,
    cutover: ModuleType,
    damaged: str,
) -> None:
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
    with cutover.verified_mirror(d, e):
        pass
    volume = d if damaged == "D" else e
    (volume.root / match / raw_file).write_bytes(b"BAD!!")
    for name in ("manifest.json", "SHA256SUMS"):
        assert (d.root / match / name).read_bytes() == (e.root / match / name).read_bytes()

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

    with pytest.raises(ValueError, match=f"{damaged} の試合.*SHA256SUMS"):
        cutover.stage2(tmp_path, d, e, apply=True, merged_commit=None)
    assert benchmark_link.is_symlink()
    for volume in d, e:
        assert (volume.root / obsolete).read_bytes() == b"recovery source"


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
