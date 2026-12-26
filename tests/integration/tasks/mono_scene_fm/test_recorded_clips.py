"""Clips without a match build give the later stages the same as a build would."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.generate_dataset.contacts import is_serve
from src.tasks.mono_scene_fm.multiview import match_ball, match_clips, recorded_clips
from src.tasks.mono_scene_fm.multiview.inspect_match import UNDECIDED
from src.tasks.mono_scene_fm.multiview.match_clips import MatchClips
from src.tasks.mono_scene_fm.multiview.rectify import Calibration
from src.tasks.mono_scene_fm.multiview.source import CAMERAS
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.test_match_players import NAME, save_match
from tests.support.tasks.mono_scene_fm.two_players import (
    DELAY,
    FRAMES,
    cameras,
    observations,
)

HIDDEN = 7  # the frame in which cam2 only guesses the ball


def ball(time: np.ndarray) -> np.ndarray:
    """[time, 3] on a line over the net."""
    path: np.ndarray = np.array([1.0, -8.0, 1.2]) + time[:, None] * [0.01, 0.25, 0.02]
    return path


def annotation(match: Path) -> dict[str, Any]:
    media = match / "clips/clip_000/media"
    rows = {}
    for camera, late in zip(cameras(), DELAY, strict=True):
        uv = camera.project(ball(np.arange(FRAMES) - late))[0]
        rows[camera.camera_id] = [
            dict(frame=t, state="observed", xy=xy) for t, xy in enumerate(uv.tolist())
        ]
    rows["cam2"][HIDDEN] |= dict(state="interpolated", xy=[5.0, 5.0])
    rows["cam2"][HIDDEN + 1] |= dict(state="out_of_frame", xy=None)
    serve = dict(
        id="s1", kind="shot", subtype="serve_overhead", frame=4, frame_uncertainty=1,
        status="certain", cameras=["cam0"], player_hint=None, in_point=True,
        evidence="the racket meets the ball",
    )  # fmt: skip
    nothing: dict[str, Any] = dict(
        cause_detail=None, undetermined_reason="other", deciding_contact_event_id=None,
        terminal_event_id=None, terminal_frame=None, winner=None, winner_end=None,
    )  # fmt: skip
    return dict(
        schema_version=1, clip="clip_000", model="somebody", effort="high",
        media_sha256={c: file_sha256(media / f"{c}.mp4") for c in CAMERAS},
        annotation=dict(
            reference_camera="cam0", ball=rows, events=[serve], excluded_events=[],
            unlabelable=[], notes="",
            point_outcome=nothing | dict(
                terminal_cause="unknown", confidence="low", rationale="none",
                evidence=dict(cameras=[], frames=[]), serve_attempts=[],
            ),
        ),
    )  # fmt: skip


@pytest.fixture
def saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A build, and what ``record`` needs to do without it."""
    match = save_match(tmp_path, observations(missing=(1, 30)))
    save_json(
        dict(
            num_frames=FRAMES, width=1920, height=1080,
            cameras=[
                dict(
                    camera_id=c.camera_id, source_frame_start=60,
                    lens_free=dict(
                        K=c.intrinsic.tolist(), R=c.rotation.tolist(),
                        t=c.translation.tolist(),
                    ),
                )
                for c in cameras()
            ],
        ),
        match / "clips/clip_000/clip.json",
    )  # fmt: skip
    (tmp_path / "balls").mkdir()
    save_json(annotation(match), tmp_path / "balls/clip_000.json")
    clocks = {
        c: dict(clock=dict(offset=late, rate=0.0, origin=0.0))
        for c, late in zip(CAMERAS, DELAY.tolist(), strict=True)
    }
    (tmp_path / "ball3d").mkdir()
    save_json(dict(video_002=clocks), tmp_path / "ball3d/calibration.json")
    save_json({}, tmp_path / "ball3d/manifest.json")
    shown = argparse.Namespace(views=lambda _: cameras())
    monkeypatch.setattr(Calibration, "read", classmethod(lambda *_: shown))
    return dict(
        match=match,
        names=["clip_000"],
        calibration=tmp_path / "ball3d",
        recording="video_002",
        balls=tmp_path / "balls",
        per_side=1,
        output=tmp_path / "record",
    )


def opened(saved: dict[str, Any], undecided: str | None = "match_007") -> MatchClips:
    return match_clips.from_arguments(
        argparse.Namespace(
            match=saved["output"],
            media=saved["match"],
            undecided_split=undecided,
            poses=None,
            cameras=None,
        )
    )


def test_a_record_is_read_like_the_build(saved: dict[str, Any]) -> None:
    recorded_clips.record(**saved)
    clips = opened(saved)
    clips.verify(clips.select(None))  # before the people were observed
    store = saved["output"] / recorded_clips.OBSERVATIONS / NAME
    store.parent.mkdir()
    built = MatchClips(saved["match"])
    a = built.read(NAME)
    (saved["match"] / "clips/clip_000/scene").rename(store)
    b = clips.read(NAME)
    assert clips.names == built.names and a.per_side == b.per_side
    assert a.start == b.start and a.observations_sha256 == b.observations_sha256
    np.testing.assert_allclose(b.view_frame, a.view_frame, atol=1e-9)
    # The way back from cam1 leaves the clip at its start. The build ends there too.
    np.testing.assert_allclose(b.clock[1, 0], np.arange(FRAMES) - DELAY[1], atol=1e-9)
    for c, d in zip(a.views.cameras, b.views.cameras, strict=True):
        np.testing.assert_array_equal(c.matrix, d.matrix)
    for p, q in zip(a.views.poses, b.views.poses, strict=True):
        np.testing.assert_array_equal(p.keypoints, q.keypoints)
    found = match_ball.locate(b, clips.ball(b))
    valid = found["valid"][0]
    assert valid[2:-2].all()
    error = np.linalg.norm(found["ball_3d"][0] - ball(np.arange(FRAMES)), axis=1)
    assert error[valid].max() < 0.01
    # cam2 fires 0.3 frames early: its frames 7 and 8 serve the instants 7 to 9.
    assert not found["observed"][2, HIDDEN : HIDDEN + 3].any()
    assert found["observed"][2, 2:HIDDEN].all()
    # What the page of the match shows of the annotation.
    (serve,) = clips.events(NAME)
    assert is_serve(serve) and (serve.frame, serve.in_point) == (4, True)
    _, guessed = clips.annotated(NAME)
    assert [np.flatnonzero(g).tolist() for g in guessed] == [[], [], [HIDDEN]]
    assert clips.split_of(NAME) is None


def other_video(saved: dict[str, Any]) -> None:
    (saved["match"] / "clips/clip_000/media/cam1.mp4").write_bytes(b"another")


def other_camera(saved: dict[str, Any]) -> None:
    path = saved["match"] / "clips/clip_000/clip.json"
    clip = json.loads(path.read_text())
    clip["cameras"][1]["lens_free"]["K"][0][0] += 1
    save_json(clip, path)


def missing_frame(saved: dict[str, Any]) -> None:
    path = saved["balls"] / "clip_000.json"
    ball = json.loads(path.read_text())
    ball["annotation"]["ball"]["cam1"].pop()
    save_json(ball, path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (other_video, "belongs to other videos"),
        (other_camera, "videos of other cameras"),
        (missing_frame, "every frame once"),
    ],
)
def test_a_record_of_things_that_differ_stops(
    saved: dict[str, Any], change: Callable[[dict[str, Any]], None], message: str
) -> None:
    change(saved)
    with pytest.raises(ValueError, match=message):
        recorded_clips.record(**saved)
    assert not saved["output"].exists()


def test_somebody_has_to_name_the_match_without_a_split(saved: dict[str, Any]) -> None:
    recorded_clips.record(**saved)
    with pytest.raises(ValueError, match="nobody has decided"):
        opened(saved, None)
    assert opened(saved).provenance()["split"] == UNDECIDED
