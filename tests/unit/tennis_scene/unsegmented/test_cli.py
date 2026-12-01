"""Check output path validation before handing media to the exporter."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.unsegmented import __main__ as cli
from src.utils.io import load_json


@pytest.mark.parametrize("escapes_output_root", [False, True])
def test_cli_resolves_mounted_outputs_and_rejects_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    escapes_output_root: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    (tmp_path / "raw").mkdir()
    offsets = tmp_path / "offsets.json"
    offsets.write_text('{"cam0": 0.0, "cam1": 0.5}')
    mount = tmp_path / "storage"
    mount.mkdir()
    (tmp_path / "outputs").symlink_to(mount)
    outside = tmp_path / "benchmark"
    outside.mkdir()
    if escapes_output_root:
        (mount / "v1").symlink_to(outside)

    destinations: list[Path] = []

    def export(*_args: object, output: Path, **_kwargs: object) -> dict[str, object]:
        destinations.append(output)
        return {"video_id": "video_000"}

    monkeypatch.setattr(cli, "export_windows", export)
    command = [
        "export",
        "--raw",
        "raw",
        "--offsets",
        "offsets.json",
        "--dataset-id",
        "meiji_4cam",
        "--video-id",
        "video_000",
        "--start",
        "1",
        "--end",
        "2",
        "--output",
        "outputs/v1/media",
        "--report",
        "outputs/v1/export.json",
    ]
    if escapes_output_root:
        with pytest.raises(SystemExit) as error:
            cli.main(command)
        assert error.value.code == 2
        assert "outside its root" in capsys.readouterr().err
        assert destinations == []
        assert list(outside.iterdir()) == []
    else:
        cli.main(command)
        assert destinations == [mount / "v1/media"]
        assert load_json(mount / "v1/export.json")["offsets_sec"] == {
            "cam0": 0.0,
            "cam1": 0.5,
        }
