"""A match as the standard pipeline saves it, through the rules of the players stage."""

import json
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import fill_boxes, fill_poses, players
from src.tasks.mono_scene_fm.multiview.filling import Source
from src.tasks.mono_scene_fm.multiview.handedness import OTHER
from src.tasks.mono_scene_fm.multiview.match_clips import MatchClips
from src.tasks.mono_scene_fm.multiview.match_players import (
    VERSION,
    draw,
    fills_of,
    locate,
    spans,
    vanished,
    write,
)
from src.tasks.mono_scene_fm.multiview.match_poses import (
    RUNTIMES,
    check,
    read_all,
    requested,
    require_lengths,
)
from src.tasks.mono_scene_fm.multiview.players import Views, load_tracked
from src.tasks.mono_scene_fm.multiview.pose_scores import REGISTERED, VITPOSE_H
from src.tasks.mono_scene_fm.multiview.source import FPS
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.tennis_scene.camera_clock import CameraClock
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.match_pipeline.__main__ import pipeline_config
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CalibrationSet,
    describe_camera_geometry,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.contracts import SourceVideo
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    ModelSpec,
    model_identities,
)
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_source import scene_source_document
from src.utils.io import json_value, save_json
from tests.support.tasks.mono_scene_fm.two_players import (
    DELAY,
    DELAYS,
    FRAMES,
    joints,
    observations,
)

NAME, CROP, RTMPOSE = "match_007-clip_000", "2" * 64, "7" * 64
MODEL = VITPOSE_H, CROP
ONE_AGAINST_TWO = (0, 1, 3)
Change = Callable[[Views], Views]


def match_clock(ids: tuple[str, ...], status: Any = "applied") -> CameraClock:
    delay = tuple((DELAYS[: len(ids)] / FPS).tolist())
    return CameraClock(ids, status, delay, (0.0,) * len(ids), {})


def clock(ids: tuple[str, ...], status: Any = "applied") -> dict[str, Any]:
    """Every camera starts at the same frame number, ``DELAYS`` frames apart."""
    line = match_clock(ids, status)
    timing = dict(
        offset_sec=0.0, source_fps=FPS, source_frame_start=60,
        source_frame_end=59 + FRAMES,
    )  # fmt: skip
    clip = dict(
        camera_ids=list(ids), num_frames=FRAMES, fps=FPS, global_start_sec=60 / FPS,
        cameras=[dict(timing, camera_id=c) for c in ids],
    )  # fmt: skip
    return line.for_clip(clip).document


def save_match(
    root: Path,
    views: Views,
    *,
    status: str = "applied",
    other: str | None = None,
    per_side: Any = 1,
    models: Any = None,
) -> Path:
    """The files that the reader opens, written by the store of the pipeline."""
    match = root / "match_007"
    clip = match / "clips" / "clip_000"
    (clip / "media").mkdir(parents=True)
    videos = []
    for video in views.source.videos:
        path = clip / "media" / f"{video.camera_id}.mp4"
        path.write_bytes(video.camera_id.encode())
        videos.append(replace(video, path=path, sha256=file_sha256(path)))
    source = replace(views.source, clip_id="match_007/clip_000", videos=tuple(videos))
    store = ClipStore(clip / "scene", scene_source_document(clip / "scene", source))

    def save(node: str, value: Any, schema: str, version: int, **identity: Any) -> Any:
        return json_value(
            store.publish(
                node, value, ArtifactCodec(type(value)), schema=schema, version=version,
                identity={"node": node, **identity}, dependencies={}, provenance={},
            )
        )  # fmt: skip

    used = {}
    for found, pose in zip(views.detections, views.poses, strict=True):
        camera = found.camera_id
        for node, value in (("detection", found), ("pose_features", pose)):
            kind = "person_detections" if value is found else "person_pose_features"
            used[f"person_{node}/{camera}"] = save(
                f"person_{node}/{camera}", value, kind, 2, settings=dict(models=models)
            )
    ids = tuple(camera.camera_id for camera in views.cameras)
    fits = SimpleNamespace(
        camera_ids=ids,
        views=[SimpleNamespace(rmse_px=0.5, frame_index=0)] * len(ids),
        excluded={},
    )
    turned = tuple(bool(camera.center[1] > 0) for camera in views.cameras)
    geometry = describe_camera_geometry(
        cast(CalibrationSet, fits), "cam0", turned, views.cameras, {}
    )
    node = "external_ball_camera_geometry"
    used[node] = save(node, CameraAlignmentOutput(geometry), "aligned_cameras", 1)
    if other is not None:
        used[other] = used[other] | dict(artifact_id="0" * 64)
    pins = dict(
        alignment=used.pop(node),
        observations=used,
        external_ball=dict(camera_clock=clock(ids, status)),
        players_per_side=per_side,
    )
    save("multiview_scene_inputs", {}, "multiview_scene_inputs", 1, pins=pins)
    (match / "scene").mkdir()
    save_json(match_clock(ids).document(), match / "scene" / "camera_clock.json")
    index = clip / "scene" / "scene.json"
    scene = dict(path=str(index.relative_to(match)), sha256=file_sha256(index))
    save_json(
        dict(clips=[dict(clip_id="match_007/clip_000", scene=scene)]),
        match / "manifest.json",
    )
    return match


def named(views: Views, model: str) -> Views:
    poses = tuple(replace(p, model_identity=model) for p in views.poses)
    return replace(views, poses=poses)


def exchanged(views: Views) -> Views:
    """The pose model takes left for right of the small player of cam0, for a while."""
    pose, found = views.poses[0], views.detections[0]
    height = found.boxes_xyxy[:, 3] - found.boxes_xyxy[:, 1]
    frame: np.ndarray = np.repeat(np.arange(FRAMES), np.diff(found.frame_offsets))
    rows = np.flatnonzero((height < 100) & (frame >= 10) & (frame < 30))
    keypoints = pose.keypoints.copy()
    keypoints[rows] = keypoints[rows][:, OTHER]
    return replace(views, poses=(replace(pose, keypoints=keypoints), *views.poses[1:]))


def pose_model(
    views: Views,
    model: str = VITPOSE_H,
    off: np.ndarray | None = None,
    who: tuple[int, ...] | None = None,
) -> Callable[[SourceVideo, PersonDetectionOutput], PersonPoseFeaturesOutput]:
    """Reads the stored skeleton in a stored box, and the true one in any other box.

    ``off`` [view, frame, 2] is how far the pictures lie from the cameras. ``who`` as
    in ``observations``.
    """
    count = len(views.cameras)
    by: np.ndarray = np.zeros((count, FRAMES, 2)) if off is None else off
    people = who or tuple(range(4 if count == 4 else 2))

    def estimate(
        video: SourceVideo, detections: PersonDetectionOutput
    ) -> PersonPoseFeaturesOutput:
        rows, v = require_alignment(video, detections), int(video.camera_id[-1])
        frames: np.ndarray = np.repeat(
            np.arange(FRAMES), np.diff(detections.frame_offsets)
        )
        stored = {b.tobytes(): i for i, b in enumerate(views.detections[v].boxes_xyxy)}
        points = []
        for frame, box in zip(frames, detections.boxes_xyxy, strict=True):
            if (row := stored.get(box.tobytes())) is not None:
                points.append(views.poses[v].keypoints[row])
                continue
            xyz = joints(np.array([frame - DELAYS[v]]), players=4)[0, people]
            uv = views.cameras[v].project(xyz.reshape(-1, 3))[0].reshape(-1, 17, 2)
            uv = uv + by[v, frame]
            middle = (box[:2] + box[2:]) / 2
            player = np.linalg.norm(uv.mean(1) - middle, axis=1).argmin()
            points.append(np.c_[uv[player], np.full(17, 0.9)].astype(np.float32))
        return PersonPoseFeaturesOutput(
            video.camera_id,
            detections.frame_offsets,
            rows,
            np.stack(points),
            model,
            CROP,
        )

    return estimate


def boxes(clips: MatchClips, output: Path) -> Path:
    write(clips, clips.select(None), output, draw, dict(version=fill_boxes.VERSION))
    return output


def test_a_match_is_read_as_the_pipeline_saved_it(tmp_path: Path) -> None:
    views = observations(missing=(1, 30))
    match = save_match(tmp_path, views)
    clips = MatchClips(match)
    clips.verify(clips.select(None))
    clip = clips.read(NAME)
    # cam1 fires 1.4 frames late, and its last frames lie outside of the clip.
    np.testing.assert_allclose(clip.view_frame, np.arange(FRAMES) + DELAY[:, None])
    for a, b in zip(clip.views.detections, views.detections, strict=True):
        np.testing.assert_array_equal(a.boxes_xyxy, b.boxes_xyxy)
    for p, q in zip(clip.views.poses, views.poses, strict=True):
        np.testing.assert_array_equal(p.keypoints, q.keypoints)
        assert p.model_identity == VITPOSE_H
    for c, d in zip(clip.views.cameras, views.cameras, strict=True):
        np.testing.assert_array_equal(c.matrix, d.matrix)
    with pytest.raises(ValueError, match="No such clip"):
        clips.select(["clip_000"])
    # A build may be kept without its videos. Those of the match have to be the same.
    (tmp_path / "kept/clips/clip_000").mkdir(parents=True)
    kept = tmp_path / "kept/clips/clip_000/media"
    (match / "clips/clip_000/media").rename(kept)
    with pytest.raises(FileNotFoundError):
        clips.verify([NAME])
    clips = MatchClips(match, media=tmp_path / "kept")
    clips.verify([NAME])
    assert clips.read(NAME).pictures.source.videos[2].path == kept / "cam2.mp4"
    (kept / "cam2.mp4").write_bytes(b"another video")
    with pytest.raises(ValueError, match="mismatch"):
        clips.verify([NAME])


def fifty(views: Views) -> Views:
    videos = tuple(replace(v, fps=50.0) for v in views.source.videos)
    return replace(views, source=replace(views.source, videos=videos))


def two(views: Views) -> Views:
    source = replace(views.source, videos=views.source.videos[:2])
    return replace(
        views, source=source, detections=views.detections[:2], poses=views.poses[:2]
    )


def shortened(views: Views) -> Views:
    """The skeletons of the last frame of cam1 are gone."""
    pose = views.poses[1]
    offsets = pose.frame_offsets.copy()
    offsets[-1] = offsets[-2]
    kept = slice(int(offsets[-1]))
    pose = replace(
        pose, frame_offsets=offsets, source_rows=pose.source_rows[kept],
        keypoints=pose.keypoints[kept],
    )  # fmt: skip
    return replace(views, poses=(views.poses[0], pose, views.poses[2]))


@pytest.mark.parametrize(
    ("change", "saved", "message"),
    [
        (fifty, {}, "found .*50.000"),
        (two, {}, r"found \('cam0', 'cam1'\)"),
        (shortened, {}, "source row mismatch"),
        (None, dict(status="imprecise"), "no accepted clock"),
        (None, dict(other="external_ball_camera_geometry"), "other .*camera_geom"),
        (None, dict(other="person_pose_features/cam2"), "other .*pose_features/cam2"),
        (None, dict(per_side=[3, 1]), "Unknown number of players"),
    ],
)
def test_a_match_that_the_rules_do_not_know_stops(
    tmp_path: Path, change: Change | None, saved: dict[str, Any], message: str
) -> None:
    views = observations(missing=(-1, -1))
    match = save_match(tmp_path, views if change is None else change(views), **saved)
    with pytest.raises(ValueError, match=message):
        MatchClips(match).read(NAME)


@pytest.mark.parametrize("wrong_names", [False, True])
def test_a_missed_player_comes_back_from_the_other_views(
    tmp_path: Path, wrong_names: bool
) -> None:
    views = observations(missing=(1, 30))
    if wrong_names:
        views = exchanged(views)
    clips = MatchClips(save_match(tmp_path, views))
    drawn = boxes(clips, tmp_path / "boxes")
    with np.load(drawn / f"{NAME}.npz") as file:
        at = np.stack([file[k] for k in ("player", "view", "frame")], 1).tolist()
    assert [0, 1, 30] in at
    # Beyond that, only what cam1 and cam2 cannot show of the first and last frames.
    assert all(v == 0 and 10 <= t < 30 or t in (0, 30, FRAMES - 1) for _, v, t in at)

    fill_poses.read(clips, drawn, tmp_path / "drawn", pose_model(views), MODEL)
    fills = fills_of(clips, drawn, tmp_path / "drawn")
    write(
        clips,
        [NAME],
        tmp_path / "players",
        partial(locate, fills=fills),
        dict(version=VERSION),
    )
    found = load_tracked(tmp_path / "players", NAME)
    assert found["fill_source"][0, 1, 30] == Source.DRAWN
    assert found["joint_valid"][:, 5:-5].all()
    truth = joints(np.arange(FRAMES)).transpose(1, 0, 2, 3)
    error = np.linalg.norm(found["joints"] - truth, axis=-1)
    assert error[found["joint_valid"]].max() < 0.005
    record = json.loads((tmp_path / "players/manifest.json").read_text())
    assert (record["version"], record["match"]) == (VERSION, "match_007")
    assert record["clips"][0]["frames"] == FRAMES


def test_another_pose_model_has_to_read_every_box(tmp_path: Path) -> None:
    """The scores of the match's model have no meaning here yet."""
    views = observations(missing=(1, 30))
    match = save_match(tmp_path, named(views, RTMPOSE))
    stored = MatchClips(match)
    with pytest.raises(ValueError, match="No joint scores are registered"):
        boxes(stored, tmp_path / "boxes")
    read_all(stored, [NAME], tmp_path / "poses", pose_model(views))
    again = MatchClips(match, tmp_path / "poses")
    for pose, expected in zip(again.read(NAME).views.poses, views.poses, strict=True):
        assert pose.model_identity == VITPOSE_H
        np.testing.assert_array_equal(pose.keypoints, expected.keypoints)

    drawn = boxes(again, tmp_path / "boxes")
    fill_poses.read(again, drawn, tmp_path / "drawn", pose_model(views), MODEL)
    assert fills_of(again, drawn, tmp_path / "drawn").read(NAME).player.size
    with pytest.raises(ValueError, match="made with other .*poses_sha256"):
        fills_of(stored, drawn, tmp_path / "drawn")
    with pytest.raises(ValueError, match="other boxes"):
        fills_of(again, tmp_path / "poses", tmp_path / "drawn")


def described(device: str, weights: Path) -> Any:
    """A pose module as far as it can be told without a GPU."""
    settings = dict(backend="tensorrt", batch_size=8)
    spec = ModelSpec("pose", dict(checkpoint=weights), "x", device, "float16", settings, object)  # fmt: skip
    return SimpleNamespace(
        model_specs=lambda: dict(pose=spec), cache_identity=lambda: dict(crop="x")
    )


def test_the_pose_model_is_checked_before_anything_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same engine under another device name is another model for the scenes."""
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"weights")
    built, here = (described(d, weights) for d in ("cuda", "cuda:0"))
    model = fill_poses.declared(built)
    monkeypatch.setitem(REGISTERED, model[0], REGISTERED[VITPOSE_H])
    views = observations(missing=(1, 30))
    poses = tuple(
        replace(p, model_identity=model[0], preprocessing_identity=model[1])
        for p in views.poses
    )
    models = json_value(model_identities(built.model_specs(), file_identity))
    match = save_match(tmp_path, replace(views, poses=poses), models=models)
    clips = MatchClips(match)
    drawn = boxes(clips, tmp_path / "boxes")
    check(clips, drawn, built)
    assert model[0] in capsys.readouterr().out
    with pytest.raises(ValueError, match=f"model {model[0]} of the stored .* here"):
        check(clips, drawn, here)
    assert capsys.readouterr().out == "pose.device: stored cuda, here cuda:0\n"

    def never(*_: Any) -> Any:
        raise AssertionError("a picture was read")

    with pytest.raises(ValueError, match="another pose model"):
        fill_poses.read(
            clips, drawn, tmp_path / "drawn", never, fill_poses.declared(here)
        )


def test_rtmpose_runs_as_in_a_match_build(tmp_path: Path) -> None:
    """Its settings are a part of the identity of the stored skeletons."""
    for name in ("work", "external", "ckpt"):
        (tmp_path / name).mkdir()
    work, external, ckpt = (tmp_path / n for n in ("work", "external", "ckpt"))
    cfg = pipeline_config(work, work, external_assets=external, person_pose="rtmpose-x")
    cfg.paths.checkpoint_root = str(ckpt)
    build = PipelineRuntimeConfig.from_config(
        cfg, bind_inputs=False, bind_ball_detection=False
    ).people
    found = RUNTIMES["rtmpose-x"](work, external, ckpt).people
    assert (found.pose, found.runtime) == (build.pose, build.runtime)


def test_skeletons_belong_to_one_build_of_the_match(tmp_path: Path) -> None:
    views = observations(missing=(1, 30))
    match = save_match(tmp_path / "a", views)
    read_all(MatchClips(match), [NAME], tmp_path / "poses", pose_model(views))
    other = save_match(tmp_path / "b", observations(missing=(1, 31)))
    with pytest.raises(ValueError, match="of this match"):
        MatchClips(other, tmp_path / "poses")


def test_every_clip_without_two_players_is_named(tmp_path: Path) -> None:
    clips = MatchClips(save_match(tmp_path, observations((-1, -1), alone=True)))
    with pytest.raises(ValueError, match=f"Failed clips: {NAME}"):
        boxes(clips, tmp_path / "boxes")
    # The same from other processes.
    with pytest.raises(ValueError, match=f"Failed clips: {NAME}"):
        write(clips, [NAME], tmp_path / "boxes", draw, {}, jobs=2)
    assert not (tmp_path / "boxes").exists()


@pytest.mark.parametrize(
    ("saved", "count", "message"),
    [
        (2, (2, 2), r"Required 2 .* missing \(1, 0\)"),
        ([2, 1], (2, 1), r"Required \[2, 1\] .* missing \(1, 0\)"),
    ],
)
def test_the_number_of_players_has_to_be_there(
    tmp_path: Path, saved: Any, count: tuple[int, int], message: str
) -> None:
    """One player stands at y < 0, two at y > 0."""
    views = observations(missing=(-1, -1), who=ONE_AGAINST_TWO)
    clips = MatchClips(save_match(tmp_path, views, per_side=saved))
    assert clips.read(NAME).per_side == count
    with pytest.raises(ValueError, match=message):
        boxes(clips, tmp_path / "boxes")


def test_one_player_against_two_goes_through_every_stage(tmp_path: Path) -> None:
    """The first player lost a detection, had a box drawn, and got its joints back."""
    views = observations(missing=(1, 30), who=ONE_AGAINST_TWO)
    clips = MatchClips(save_match(tmp_path, views, per_side=[1, 2]))
    drawn = boxes(clips, tmp_path / "boxes")
    estimate = pose_model(views, who=ONE_AGAINST_TWO)
    fill_poses.read(clips, drawn, tmp_path / "drawn", estimate, MODEL)
    work = partial(locate, fills=fills_of(clips, drawn, tmp_path / "drawn"))
    write(clips, [NAME], tmp_path / "players", work, dict(version=VERSION))
    found = load_tracked(tmp_path / "players", NAME)
    assert found["rows"].shape == (3, 3, FRAMES)
    assert found["fill_source"][0, 1, 30] == Source.DRAWN
    assert not found["undecided"][:, 2:-2].any()
    truth = joints(np.arange(FRAMES), players=4)[:, ONE_AGAINST_TWO]
    error = np.linalg.norm(
        found["joints"][:, None] - truth.transpose(1, 0, 2, 3)[None], axis=-1
    )
    worst = np.where(found["joint_valid"][:, None], error, 0).max((2, 3))
    who = worst.argmin(1).tolist()
    assert who[0] == 0 and {*who[1:]} == {1, 2}
    assert worst[range(3), who].max() < 0.005
    asked = requested(clips, tmp_path / "players", [NAME])[NAME].selections
    assert [person.person_id for person in asked] == [0, 1, 2]
    (row,) = json.loads((tmp_path / "players/manifest.json").read_text())["clips"]
    assert (row["per_side"], row["vanished"]) == ([1, 2], [0, 0, 0])


def test_a_long_body_stops_before_the_engine() -> None:
    def clip(*frames: int) -> Any:
        asked = [SimpleNamespace(source_frames=np.arange(n)) for n in frames]
        return SimpleNamespace(selections=[SimpleNamespace(requests=asked)])

    require_lengths(dict(a=clip(2048), b=clip(1500, 1500)), 2048)
    with pytest.raises(ValueError, match=r"reads 2048 frames, not \{'b': 2256\}"):
        require_lengths(dict(a=clip(100), b=clip(300, 2256)), 2048)


def test_nobody_keeps_a_detection_that_went_to_two_players(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    views = observations(missing=(-1, -1), count=4)
    clip = MatchClips(save_match(tmp_path, views, per_side=2)).read(NAME)
    first = players.identify(clip.views, clip.view_frame, (2, 2))
    found, calls = players.tracked, []

    def once(*args: Any) -> Any:
        people = found(*args)
        calls.append(1)
        if len(calls) == 2:  # after the match, the players alone for the first time
            rows = people.source_rows.copy()
            rows[0, 2, 25], rows[1, 2, 25] = rows[1, 2, 25], -1
            people = replace(people, source_rows=rows)
        return people

    monkeypatch.setattr(players, "tracked", once)
    result = players.locate(clip.views, first, clip.view_frame, (2, 2), fills=None)
    assert len(calls) == 3
    ((player, view, _), *rest) = np.argwhere(result.disputed).tolist()
    assert view == 2 and all(row[:2] == [player, view] for row in rest)
    assert (result.rows[result.disputed] == -1).all()
    kept = ~result.disputed
    assert np.array_equal(result.rows[kept], first[kept])
    # Three views are left, so the player keeps the joints.
    assert result.people.skeleton.valid[result.order[player], 25].all()


def test_four_players_before_four_cameras_keep_their_places(tmp_path: Path) -> None:
    """The same player lost a detection, had a box drawn, and got its joints back."""
    views = observations(missing=(1, 30), count=4)
    clips = MatchClips(save_match(tmp_path, views, per_side=2))
    drawn = boxes(clips, tmp_path / "boxes")
    with np.load(drawn / f"{NAME}.npz") as file:
        inside = (file["frame"] > 1) & (file["frame"] < FRAMES - 2)
        (row,) = np.flatnonzero(inside)
        lost = int(file["player"][row])
        assert (file["view"][row], file["frame"][row]) == (1, 30)
        assert file["reference_views"][row].tolist() == [True, False, True, True]
    fill_poses.read(clips, drawn, tmp_path / "drawn", pose_model(views), MODEL)
    work = partial(locate, fills=fills_of(clips, drawn, tmp_path / "drawn"))
    write(clips, [NAME], tmp_path / "players", work, dict(version=VERSION))
    found = load_tracked(tmp_path / "players", NAME)
    assert found["rows"].shape == (4, 4, FRAMES)
    assert found["fill_source"][lost, 1, 30] == Source.DRAWN
    assert not found["undecided"][:, 2:-2].any()
    truth = joints(np.arange(FRAMES), players=4).transpose(1, 0, 2, 3)
    error = np.linalg.norm(found["joints"][:, None] - truth[None], axis=-1)
    worst = np.where(found["joint_valid"][:, None], error, 0).max((2, 3))
    who = worst.argmin(1).tolist()
    # Players 0 and 2 are on the side of -Y, which comes first.
    assert who[lost] == 0 and {*who[:2]} == {0, 2} and {*who[2:]} == {1, 3}
    assert worst[range(4), who].max() < 0.005
    record = json.loads((tmp_path / "players/manifest.json").read_text())
    assert record["clips"][0]["per_side"] == [2, 2]
    assert record["clips"][0]["vanished"] == [0, 0, 0, 0]


def test_a_player_whom_a_later_match_loses_is_listed() -> None:
    """With one camera left there is no loss, and a player never found is none either."""
    first: np.ndarray = np.zeros((2, 3, FRAMES), np.int64)
    first[1, 1:, 40:] = -1  # one view alone
    last = first.copy()
    last[0, :, 20:30], last[0, :2, 35:], last[1] = -1, -1, -1
    gone = vanished(first, last, np.tile(np.arange(FRAMES, dtype=float), (3, 1)))
    assert spans(gone) == [
        dict(player=0, frames=[20, 29]), dict(player=1, frames=[0, 39])
    ]  # fmt: skip
