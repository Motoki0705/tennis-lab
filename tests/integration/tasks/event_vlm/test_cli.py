from pathlib import Path

import pytest

from src.tasks.event_vlm import __main__ as cli


def test_generate_resolves_project_relative_paths_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    benchmark = project / "benchmark"
    benchmark.mkdir(parents=True)
    manifest = project / "prediction.json"
    manifest.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", project)
    calls = []

    def generate(
        benchmark: Path,
        manifest: Path,
        pin: str,
        output: Path,
        *,
        workers: int,
        clip_ids: list[str],
    ) -> None:
        calls.append((benchmark, manifest, pin, output, workers, clip_ids))

    monkeypatch.setattr(cli, "generate_dataset", generate)
    pin = "1" * 64
    cli.main(
        [
            "generate",
            "--benchmark",
            "benchmark",
            "--prediction-manifest",
            str(manifest),
            "--prediction-sha256",
            pin,
            "--output",
            "release/new",
            "--workers",
            "2",
            "--clip-id",
            "video_000/clip_027",
        ]
    )
    assert calls == [
        (benchmark, manifest, pin, project / "release/new", 2, ["video_000/clip_027"])
    ]


def test_replay_validates_archived_inputs_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    archived = tmp_path / "archived"
    output = tmp_path / "output"
    calls: list[tuple[Path, ...]] = []

    def replay(*paths: Path) -> None:
        calls.append(paths)

    monkeypatch.setattr(cli, "replay", replay)
    args = [
        "replay",
        "--prepared",
        str(prepared),
        "--checkpoint",
        str(checkpoint),
        "--archived-run",
        str(archived),
        "--output",
        str(output),
    ]
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert "event_vlm.inputs.archived_run" in capsys.readouterr().err
    assert calls == []
    assert not output.exists()
    archived.mkdir()
    cli.main(args)
    assert calls == [(prepared, checkpoint, archived, output)]
