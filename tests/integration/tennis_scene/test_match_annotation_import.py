"""Start a match build from finished annotations, without the Codex turns."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.ball_positions import load_ball_positions
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.human_annotation.export import ExportSettings
from src.tennis_scene.human_annotation.storage import load_annotation, save_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline import __main__ as command
from src.tennis_scene.match_pipeline import ai_annotation
from src.tennis_scene.match_pipeline.clip_encoder import clip_encoder
from src.tennis_scene.match_pipeline.gpu_queue import MatchGPUQueue
from src.tennis_scene.match_pipeline.inputs import export_media, media_plans
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.checksum import dual_sha256
from src.utils.video import VideoWriter
from tests.integration.tennis_scene.test_match_pipeline import (
    CAMERAS,
    CLIP,
    CLIPS,
    _estimate,
    _source,
)

pytestmark = pytest.mark.system_deps

AUTHOR = {"model": "claude-opus-5-6", "effort": "xhigh"}


@dataclass(frozen=True)
class _Build:
    source: MatchLayout
    output: MatchLayout
    annotations: Path
    gpu_stages: list[str]

    @property
    def workspace(self) -> Path:
        return self.output.root.with_name(f".{self.output.match_id}-build")

    @property
    def working(self) -> MatchLayout:
        return MatchLayout(self.workspace / "working" / self.output.match_id)

    def edit(self, change: Callable[[dict[str, Any]], object]) -> None:
        path = self.annotations / f"{CLIP}.json"
        document = json.loads(path.read_bytes())
        change(document)
        path.write_text(json.dumps(document))

    def run(self, *options: str) -> int:
        status: int = command.main(
            [
                str(self.source.root),
                "--output",
                str(self.output.root),
                "--players-per-side",
                "1",
                "--annotations",
                str(self.annotations),
                "--codex-binary",
                "codex-that-is-not-installed",
                *options,
            ]
        )
        return status


@pytest.fixture
def build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Build:
    """A match with exported clips, one annotation per clip and no GPU."""
    source = MatchLayout(tmp_path / "match_001")
    _source(source)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    settings = ExportSettings(source.root, None, None, None, 17, False)
    for plan in media_plans(source, settings):
        export_media(plan, settings, receipts, clip_encoder("cpu", None))
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    for name in CLIPS:
        document = {
            "schema_version": 1,
            "clip": name,
            **AUTHOR,
            "media_sha256": {
                camera: dual_sha256(source.clip_video(name, camera))
                for camera in CAMERAS
            },
            "annotation": _estimate(),
        }
        (annotations / f"{name}.json").write_text(json.dumps(document))

    for variable in ("TENNIS_RUN_ID", "TENNIS_GPU_RESOURCE"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(command, "checkout_identity", lambda _: ("a" * 40, "b" * 64))
    monkeypatch.setattr(command, "source_digests", lambda _: {"fixture": "c" * 64})
    monkeypatch.setattr(command, "match_model_identity", lambda _: {"fixture": 1})
    monkeypatch.setattr(
        ai_annotation, "_invoke", lambda *_, **__: pytest.fail("Codex was started")
    )
    gpu_stages: list[str] = []

    def stop(_queue: Any, stage: Any, _payload: Any) -> None:
        gpu_stages.append(stage.value)
        raise RuntimeError("the fixture has no GPU")

    monkeypatch.setattr(MatchGPUQueue, "run", stop)
    return _Build(
        source, MatchLayout(tmp_path / "output" / "match_001"), annotations, gpu_stages
    )


def test_build_takes_annotations_and_their_videos(
    build: _Build, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    assert build.run() == 1
    assert "the fixture has no GPU" in caplog.text
    assert build.gpu_stages == ["court_seeds"]

    stages = json.loads((build.workspace / "progress.json").read_bytes())["stages"]
    clips = {
        clip.inputs.record.clip_name: clip
        for clip in prepare_video_inputs(build.working.root)
    }
    assert set(clips) == set(CLIPS)
    for name, clip in clips.items():
        # The frames and pixels of an annotation hold for these exact videos only.
        for camera in CAMERAS:
            copied = build.working.clip_video(name, camera)
            assert (
                copied.read_bytes() == build.source.clip_video(name, camera).read_bytes()
            )
            assert not copied.samefile(build.source.clip_video(name, camera))
        details = stages[f"ai_annotation/{name}"]["details"]
        assert {key: details[key] for key in AUTHOR} == AUTHOR
        path = build.working.ball_positions_json(name)
        load_ball_positions(
            path,
            ClipManifest.load(clip.inputs.clip_dir),
            media_sha256=clip.inputs.media_sha256,
        )
        ball = json.loads(path.read_bytes())
        assert ball["metadata"]["annotation"] == AUTHOR
        assert [row["xy"] for row in ball["cameras"]["cam2"]["frames"]] == [
            [22, 24],
            [23, 25],
            None,
        ]

    # The later event stage reads the receipt in the same form as after Codex.
    clip = clips[CLIP]
    geometry: Any = SimpleNamespace(
        alignment=SimpleNamespace(camera_ids=clip.media.source.camera_ids),
        provenance={
            "ball_positions_sha256": dual_sha256(build.working.ball_positions_json(CLIP))
        },
        camera_sides={"cam0": -1, "cam1": 1, "cam2": -1},
    )
    ai_annotation.materialize_events(
        build.working, clip, build.workspace / "ai_annotation", None, geometry
    )
    events = read_event_annotation(build.working.ball_events_json(CLIP))
    assert events.created_by == AUTHOR["model"]
    outcome = events.point_outcome.model_dump()
    assert outcome["annotation"] == AUTHOR
    # The winner stands at the near end of cam1, and nobody entered a score.
    assert outcome["winner_side"] == 1
    assert outcome["winner_team"] is None

    capsys.readouterr()
    assert build.run() == 1
    assert f"ai_annotation/{CLIP}: reused" in capsys.readouterr().out


def test_drill_states_the_players_of_each_side_and_clip(
    build: _Build, caplog: pytest.LogCaptureFixture
) -> None:
    drill = ("--players-per-side", "1:2", "--clip-players", f"{CLIPS[1]}=1")
    assert build.run(*drill, "--clip-players", "clip_999=2") == 1
    assert "--clip-players must name selected clips once" in caplog.text
    assert build.gpu_stages == []
    # The counts are settings of the build: the same output accepts no others.
    assert build.run(*drill) == 1
    assert build.gpu_stages == ["court_seeds"]
    caplog.clear()
    assert build.run("--players-per-side", "1:2") == 1
    assert "Match build inputs or settings changed" in caplog.text


@pytest.mark.parametrize(
    "options",
    [
        ("--players-per-side", "1:2"),
        ("--players-per-side", "1", "--clip-players", f"{CLIP}=2"),
        ("--players-per-side", "3", "--annotations", "."),
        ("--players-per-side", "1", "--annotations", ".", "--clip-players", CLIP),
    ],
)
def test_unusable_player_counts_are_rejected(options: tuple[str, ...]) -> None:
    # Codex reads one number of players per side from its input file.
    with pytest.raises(SystemExit):
        command.main(["match_001", "--output", "out", *options])


def test_long_clip_stops_before_the_gpu_until_it_is_allowed(
    build: _Build, caplog: pytest.LogCaptureFixture
) -> None:
    recording = build.source.raw_video(CAMERAS[0])
    with VideoWriter(recording, fps=30.0) as writer:
        for _ in range(2060):
            writer.write_frame(np.zeros((48, 64, 3), np.uint8))
    for camera in CAMERAS[1:]:
        shutil.copyfile(recording, build.source.raw_video(camera))
    project, digest = load_annotation(build.source)
    clips = [replace(clip, start_sec=0.0, end_sec=0.1) for clip in project.clips]
    clips[1] = replace(clips[1], end_sec=2050 / 30)
    save_annotation(
        build.source, replace(project, clips=clips), expected_digest=digest
    )

    assert build.run() == 1
    assert f"{CLIPS[1]} has 2050 (2050 frames, 68.3 s)" in caplog.text
    assert "--max-sampled-frames 2050" in caplog.text
    # Nothing is registered yet, so the same output accepts the longer clips.
    assert not (build.workspace / "progress.json").exists()
    assert build.run("--max-sampled-frames", "2050") == 1
    stages = json.loads((build.workspace / "progress.json").read_bytes())["stages"]
    assert stages["match_inputs"]["status"] == "complete"
    assert build.gpu_stages == []


def test_frame_limit_is_a_setting_only_when_it_is_given(
    build: _Build, caplog: pytest.LogCaptureFixture
) -> None:
    assert build.run() == 1
    identity = json.loads((build.workspace / "progress.json").read_bytes())["identity"]
    assert identity["reconstruction"] == document_digest(
        {"models": {"fixture": 1}, "players_per_side": 1}
    )
    assert build.run("--max-sampled-frames", "3072") == 1
    assert "Match build inputs or settings changed" in caplog.text


def test_changed_annotation_needs_a_new_output(
    build: _Build, caplog: pytest.LogCaptureFixture
) -> None:
    assert build.run() == 1
    build.edit(lambda saved: saved["annotation"].update(notes="Edited later"))
    assert build.run() == 1
    assert "Match build inputs or settings changed" in caplog.text
    assert build.gpu_stages == ["court_seeds"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param(
            lambda build: (build.annotations / f"{CLIP}.json").unlink(),
            f"Clips without an annotation: {CLIP}",
            id="clip-without-annotation",
        ),
        pytest.param(
            lambda build: build.edit(lambda saved: saved.update(clip=CLIPS[1])),
            f"{CLIP}: the annotation belongs to {CLIPS[1]}",
            id="annotation-of-another-clip",
        ),
        pytest.param(
            lambda build: build.edit(
                lambda saved: saved["media_sha256"].update(cam1="0" * 64)
            ),
            f"clips/{CLIP}/media/cam1.mp4",
            id="annotation-of-other-pixels",
        ),
        pytest.param(
            lambda build: build.edit(lambda saved: saved["media_sha256"].pop("cam1")),
            f"{CLIP}: the annotation covers other cameras",
            id="camera-without-video-checksum",
        ),
        pytest.param(
            lambda build: build.edit(
                lambda saved: saved["annotation"]["ball"]["cam2"].pop()
            ),
            f"{CLIP}: ball.cam2: expected 3 rows, got 2",
            id="missing-frame",
        ),
        pytest.param(
            lambda build: build.edit(lambda saved: saved.pop("effort")),
            f"{CLIP}: effort: Field required",
            id="unknown-author",
        ),
    ],
)
def test_unusable_annotation_stops_before_the_gpu(
    build: _Build,
    caplog: pytest.LogCaptureFixture,
    change: Callable[[_Build], object],
    reason: str,
) -> None:
    change(build)
    assert build.run() == 1
    assert reason in caplog.text
    assert build.gpu_stages == []


def test_match_without_exported_clips_is_not_exported_again(
    build: _Build, caplog: pytest.LogCaptureFixture
) -> None:
    build.source.clips_dir.rename(build.source.root.parent / "moved-clips")
    assert build.run() == 1
    assert f"{CLIP}: the match has no exported clip" in caplog.text
    assert build.gpu_stages == []


@pytest.mark.parametrize(
    "option", ["--rebuild", "--annotation-model=gpt-6.1-sol", "--export-encoder=cpu"]
)
def test_import_rejects_options_that_it_would_ignore(
    build: _Build, option: str
) -> None:
    with pytest.raises(SystemExit):
        build.run(option)
