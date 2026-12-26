"""The page of a post-processed match draws its 3D where the pictures show it."""

import json
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import fill_poses, match_ball
from src.tasks.mono_scene_fm.multiview.inspect_placed import PlacedMatch
from src.tasks.mono_scene_fm.multiview.inspection import (
    MOVED_PX,
    document,
    own_frames,
    shown_views,
    summary,
)
from src.tasks.mono_scene_fm.multiview.match_clips import MatchClips
from src.tasks.mono_scene_fm.multiview.match_players import (
    VERSION,
    fills_of,
    locate,
    write,
)
from src.tasks.mono_scene_fm.multiview.players import load_tracked
from src.tennis_scene.analytics.ingest.annotation import AnnotatedEvent
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.test_match_cameras import (
    OFF,
    camera_file,
    moved,
)
from tests.integration.tasks.mono_scene_fm.test_match_players import (
    MODEL,
    NAME,
    boxes,
    pose_model,
    save_match,
)
from tests.support.tasks.mono_scene_fm.two_players import (
    DELAY,
    FRAMES,
    observations,
)

GUESS = 25  # the frame of cam2 in which the annotator guessed the ball


def flight(time: np.ndarray) -> np.ndarray:
    path: np.ndarray = np.stack([0.02 * time, 0.3 * time - 9, 1 + 0.01 * time], -1)
    return path


def event(frame: int, kind: str, subtype: str | None) -> AnnotatedEvent:
    return AnnotatedEvent(
        str(frame), frame, kind, subtype, "certain", 1, None, True, True, None, {}
    )


@pytest.fixture
def versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every stage of the package, and bodies that stand on the hips."""
    views = observations(missing=(1, 30))
    pictures = moved(views)
    clips = MatchClips(
        save_match(tmp_path, pictures), cameras=camera_file(tmp_path, views)
    )
    drawn = boxes(clips, tmp_path / "boxes")
    estimate = pose_model(pictures, off=OFF)
    fill_poses.read(clips, drawn, tmp_path / "drawn", estimate, MODEL)
    work = partial(locate, fills=fills_of(clips, drawn, tmp_path / "drawn"))
    write(clips, [NAME], tmp_path / "players", work, dict(version=VERSION))

    uv = tuple(
        c.project(flight(np.arange(FRAMES) - d))[0] + off
        for c, d, off in zip(views.cameras, DELAY, OFF, strict=True)
    )
    guessed = tuple(np.zeros((3, FRAMES), np.bool_))
    guessed[2][GUESS] = True
    monkeypatch.setattr(MatchClips, "annotated", lambda *_: (uv, guessed))
    events = (event(6, "shot", "serve_overhead"), event(40, "bounce", None))
    monkeypatch.setattr(MatchClips, "events", lambda *_: events)
    match_ball.build(clips, [NAME], tmp_path / "balls")

    found, still = load_tracked(tmp_path / "players", NAME), np.zeros((2, FRAMES))
    valid = np.ones((2, FRAMES), np.bool_)
    valid[1, 20:30] = False  # only a position
    bodies = dict(
        position=found["hip"], position_valid=np.ones_like(valid), valid=valid,
        yaw=still, global_orient=np.zeros((2, FRAMES, 3)),
        body_pose=np.zeros((2, FRAMES, 63)), betas=np.zeros((2, 10)), scale=np.ones(2),
    )  # fmt: skip
    (tmp_path / "placed").mkdir()
    np.savez(tmp_path / f"placed/{NAME}.npz", **bodies)
    save_json(
        dict(
            players_sha256=file_sha256(tmp_path / "players/manifest.json"),
            clips=[
                dict(clip=NAME, sha256=file_sha256(tmp_path / f"placed/{NAME}.npz"))
            ],
        ),
        tmp_path / "placed/manifest.json",
    )
    return dict(
        clips=clips,
        players=tmp_path / "players",
        bodies=tmp_path / "placed",
        balls=tmp_path / "balls",
    )


def test_the_3d_lies_on_the_people_and_the_ball_of_the_videos(
    versions: dict[str, Any],
) -> None:
    match = PlacedMatch(**versions)
    assert match.names == [NAME]
    clip = match.read(NAME)
    # cam0 stands at y < 0, so the player there is the near one.
    assert (clip.who, clip.split, clip.starts) == (("near", "far"), None, "serve")
    shown, inside = shown_views(clip), slice(3, -3)
    for v, view in enumerate(shown):
        (people,), drawn = view.people, view.space_joints
        seen = people.seen[inside, :, None] & np.isfinite(drawn[inside]).all(-1)
        assert seen.mean() > 0.9
        off = np.linalg.norm(drawn - people.joints[..., :2], axis=-1)[inside]
        assert off[seen].max() < 0.5  # without the motion up to 4 px
        ball = np.linalg.norm(view.space_ball - view.ball, axis=-1)
        frames = own_frames(clip)[v]
        playing = (frames >= 10) & (frames <= 36)
        assert np.nanmax(ball[playing]) < 0.5 and np.isfinite(ball[playing]).all()
        assert view.guessed[frames == GUESS].all() == (v == 2 or GUESS not in frames)

    page = document(clip, None)
    assert page["place"]["near"] == [None] * page["frames"]
    assert [t for t, x in enumerate(page["place"]["far"]) if x] == list(range(10, 15))
    assert [e["k"] for e in page["events"]] == ["hit", "bounce", "end"]
    row = summary(clip, shown)
    # Only the drift counts, not how far a camera lies off for all of the match.
    assert row["moved"]["px"] == pytest.approx(1.0, abs=0.05) and MOVED_PX > 1.0
    assert row["near"]["pose"] == 1 and row["far"]["place"] == pytest.approx(
        1 / 6, abs=0.02
    )
    assert (
        match.label
        == f"match_007-{file_sha256(versions['bodies'] / 'manifest.json')[:8]}"
    )


def test_versions_that_do_not_belong_together_are_not_shown(
    versions: dict[str, Any],
) -> None:
    path = versions["bodies"] / "manifest.json"
    record = json.loads(path.read_text())
    save_json(record | dict(players_sha256="0" * 64), path)
    with pytest.raises(ValueError, match="placed on another version"):
        PlacedMatch(**versions)
    save_json(record, path)
    # Without the file of the cameras the videos would seem to have moved.
    other = MatchClips(versions["clips"].match.layout.root)
    with pytest.raises(ValueError, match="made with other .*cameras_sha256"):
        PlacedMatch(**versions | dict(clips=other))
