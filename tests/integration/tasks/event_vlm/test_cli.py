from pathlib import Path

import pytest

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm import __main__ as cli
from src.tasks.event_vlm.dataset import DATASET_SCHEMA, find_window
from src.tasks.event_vlm.inputs import InputSettings, derive_input, render_frame_sheets
from src.tasks.event_vlm.schema import Asset, FrameClock, Split, Window, WindowView
from src.utils.io import write_json_atomic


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


@pytest.mark.parametrize("split", ["val", "test"])
def test_teacher_sheet_rejects_held_out_windows_before_decoding(
    tmp_path: Path, split: Split
) -> None:
    candidate_id = "video_000/clip_043/upstream_pred/242-shot"
    clock = FrameClock(time_base=(1, 60_000), first_pts=0, pts_step=1001)
    media = Asset(path="cam0.mp4", sha256="a" * 64)
    window = Window(
        candidate_id=candidate_id,
        clip_id="video_000/clip_043",
        split=split,
        original_fps=(60_000, 1001),
        clip_frames=300,
        source_start=220,
        source_stop=260,
        target_frame=242,
        camera_views=(
            WindowView(
                camera_id="cam0",
                source=media,
                video=media,
                source_clock=clock,
                window_clock=clock,
                size=(1920, 1080),
            ),
        ),
    )
    windows = tmp_path / "windows.jsonl"
    windows.write_text(window.model_dump_json() + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema_version": DATASET_SCHEMA,
            "records": [{"path": windows.name, "sha256": sha256_file(windows)}],
        },
    )
    pin = sha256_file(manifest)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=f"requires the train split, received {split}"):
        cli.main(
            [
                "sheet",
                "--dataset",
                str(tmp_path),
                "--manifest-sha256",
                pin,
                "--candidate-id",
                candidate_id,
                "--view",
                "cam0",
                "--before-s",
                "0",
                "--after-s",
                "0",
                "--fps",
                "8",
                "--output",
                str(output),
            ]
        )
    evaluation_window = find_window(tmp_path, pin, candidate_id, for_training=False)
    assert evaluation_window == window
    plan = derive_input(
        evaluation_window,
        InputSettings(
            before_s=0.0, after_s=0.0, sample_fps=(8, 1), camera_ids=("cam0",)
        ),
    )
    with pytest.raises(ValueError, match=f"requires the train split, received {split}"):
        render_frame_sheets(plan, tmp_path, output)
    assert not output.exists()
