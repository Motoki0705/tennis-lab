"""Known three-camera rig, clocks and ball: recovery, held-out error and refusal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.mono_scene_fm.multiview import (
    ball3d,
    checks,
    match_solve,
    paint,
    report,
    solve,
    validate,
)
from src.tasks.mono_scene_fm.multiview.lens import Array, LensCamera
from src.tasks.mono_scene_fm.multiview.source import (
    CAMERAS,
    FPS,
    RECORDINGS,
    Clip,
    observed,
)
from src.utils.geometry.triangulation import PinholeCamera, PointRejection

CLOCKS = (
    solve.Clock(0, 0, 9000),
    solve.Clock(2905.44, -1.9e-5, 9000),
    solve.Clock(-1917.58, 2e-6, 9000),
)
STARTS = (4000, 9000, 14000)  # cam0 raw frame of each clip
FRAMES = 100


def look(index: int, centre: tuple, target: tuple, f: float, k: tuple) -> LensCamera:
    forward = np.subtract(target, centre) / np.linalg.norm(np.subtract(target, centre))
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(forward, right), forward])
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1]], float)
    pose = PinholeCamera(CAMERAS[index], K, R, -R @ np.array(centre, float))
    return LensCamera(pose, solve.LENSES[index], k)


def true_cameras() -> tuple[LensCamera, ...]:
    return (
        look(0, (8.6, -18.6, 2.8), (0.5, -2, 0.5), 628, (0.05, 0.01)),
        look(1, (-6.9, -18.6, 2.9), (0.8, -3, 0.5), 1048, (-0.03, 0.0)),
        look(2, (-0.3, 18.7, 2.7), (0.4, 2, 0.5), 1052, (-0.03, -0.01)),
    )


def ball(t: Array, clip: int) -> Array:
    """Asymmetric rally: lateral drift, end-to-end travel and ballistic hops."""
    hop = np.mod(t * 1.1 + 0.2 * clip, 1.0) / 1.1
    position: Array = np.stack(
        [
            3.5 * np.sin(2.3 * t + clip) + 0.4 * t,
            9 * np.cos(2.1 * t + 0.8 * clip),
            0.05 + 0.5 * 9.81 * hop * (1 / 1.1 - hop),
        ],
        -1,
    )
    return position


@pytest.fixture(scope="module")
def clips() -> list[Clip]:
    """Every camera samples the ball at its own shutter times, with gaps and blunders."""
    rng = np.random.default_rng(4891)
    result = []
    for number, start in enumerate(STARTS):
        starts = (start, start + 2905, start - 1918)
        uv = []
        for camera, clock, first in zip(true_cameras(), CLOCKS, starts, strict=True):
            t = (clock.inverse(first + np.arange(FRAMES, dtype=float)) - start) / FPS
            seen = camera.project(ball(t, number))[0]
            seen += rng.normal(0, 0.2, seen.shape)
            uv.append(seen)
        track = np.stack(uv)
        track[0, 40:46] = np.nan
        track[1, 70:80] = np.nan
        track[2, 60:63] += [90.0, -70.0]
        result.append(Clip(f"video_000/clip_{number:03d}", starts, track, (), ()))
    return result


def true_paint(pixel_noise: float = 0.2) -> list[tuple[Array, ...]]:
    rng = np.random.default_rng(1)
    world = paint.court_paint()[0][::4]
    views: list[tuple[Array, ...]] = []
    for camera in true_cameras():
        uv, normal = (a[::4] for a in paint.curve(camera))
        uv = uv + normal * rng.normal(0, pixel_noise, (len(uv), 1))
        views.append((world, uv, normal))
    return views


def disturbed() -> list[LensCamera]:
    """A start several pixels off, without lens distortion."""
    shift = np.array([0.02, 0, 0, 0.01, -0.008, 0.006, 0.03, -0.02, 0.04])
    return [
        solve.unpack_camera(
            np.r_[(p := solve.pack_camera(c))[0], 0, 0, p[3:]] + shift, c
        )
        for c in true_cameras()
    ]


@pytest.fixture(scope="module")
def rig(clips: list[Clip]) -> solve.Rig:
    return solve.fit(clips[:2], {"video_000": true_paint()}, disturbed())[0]


def test_recovers_cameras_and_drifting_clocks(rig: solve.Rig) -> None:
    for found, true in zip(rig.cameras, true_cameras(), strict=True):
        np.testing.assert_allclose(found.pinhole.center, true.pinhole.center, atol=0.06)
        world = np.array([[0, 0, 3.0], [-4, 9, 1], [3, -8, 2]])
        error = found.project(world)[0] - true.project(world)[0]
        assert np.abs(error).max() < 1.0
    for clock, reference in zip(rig.clocks["video_000"], CLOCKS, strict=True):
        fitted, later = np.array([4000.0, 9000]), np.array([14000.0])
        # 0.1 frame is 5 cm at 30 m/s; the drift extrapolates less precisely.
        np.testing.assert_allclose(clock(fitted), reference(fitted), atol=0.1)
        np.testing.assert_allclose(clock(later), reference(later), atol=0.2)


LATE = (0.0, 0.8, -1.3, 2.1)  # frames of the four cameras of a match


def match_cameras() -> tuple[LensCamera, ...]:
    """Four cameras of the pipeline, on pictures without a lens."""
    places = ((8.6, -18.6, 2.8), (-6.9, -18.6, 2.9), (-0.3, 18.7, 2.7), (7.5, 18.4, 3))
    cameras = []
    for v, centre in enumerate(places):
        c = look(0, centre, (0.4, -centre[1] / 9, 0.5), 1040 + 5 * v, (0.0, 0.0))
        name = replace(c.pinhole, camera_id=f"cam{v}")
        cameras.append(LensCamera(name, "radial", (0.0, 0.0)))
    return tuple(cameras)


def near(cameras: Sequence[LensCamera]) -> list[LensCamera]:
    """Ten pixels off. The cameras of the pipeline are closer than that."""
    shift = np.array([0.01, 0, 0, 0.002, -0.0015, 0.0015, 0.005, -0.005, 0.01])
    return [solve.unpack_camera(solve.pack_camera(c) + shift, c) for c in cameras]


def match_clips() -> list[Clip]:
    """In every clip another camera loses the ball for a while."""
    rng, result = np.random.default_rng(3), []
    for number, start in enumerate(STARTS):
        time: Array = start + np.arange(FRAMES, dtype=float)
        uv = np.stack(
            [
                c.project(ball((time - late - start) / FPS, number))[0]
                for c, late in zip(match_cameras(), LATE, strict=True)
            ]
        )
        uv += rng.normal(0, 0.2, uv.shape)
        uv[number, 20:60] = np.nan
        result.append(Clip(f"match_003/clip_{number:03d}", (start,) * 4, uv, (), ()))
    return result


def test_four_cameras_without_lenses_are_found_from_three_views_of_the_ball() -> None:
    true, clips = match_cameras(), match_clips()[:2]
    world = paint.court_paint()[0][::4]
    views = [(world, *(a[::4] for a in paint.curve(c))) for c in true]
    rig, record = solve.fit(clips, {"match_003": views}, near(true), fixed_lenses=True)
    for found, camera in zip(rig.cameras, true, strict=True):
        assert found.k == (0.0, 0.0)
        assert found.pinhole.camera_id == camera.pinhole.camera_id
        error = found.pinhole.center - camera.pinhole.center
        assert np.linalg.norm(error) < 0.06
    found_late = [clock.offset for clock in rig.clocks["match_003"]]
    np.testing.assert_allclose(found_late, LATE, atol=0.1)
    assert record["frames"] > 1.5 * FRAMES  # also those that one view lost
    with pytest.raises(ValueError, match="views or more, the same in all"):
        solve.fit(clips, {"match_003": views}, near(true)[:3], fixed_lenses=True)


def court(camera: LensCamera) -> np.ndarray:
    """White lines and the tape of the net on green turf."""
    image: np.ndarray = np.full((1080, 1920, 3), (60, 110, 40), np.uint8)
    x = np.linspace(-5.5, 5.5, 40)
    tapes = [np.c_[x, 0 * x, 0 * x + z] for z in (0.88, 0.95)]
    for line in [*paint.court_paint()[0].reshape(-1, paint.SAMPLES, 3), *tapes]:
        points = np.round(camera.project(line)[0] * 16).astype(np.int32)
        cv2.polylines(image, [points], False, (235, 235, 235), 3, cv2.LINE_AA, shift=4)
    return cv2.GaussianBlur(image, (3, 3), 0.7)


def test_the_cameras_of_a_match_are_checked_on_clips_that_were_not_fitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    true = match_cameras()
    stills = tuple(map(court, true))
    time: Array = np.arange(FRAMES, dtype=float)
    in_use = np.stack([time + late for late in LATE])
    seen = [match_solve.Seen(c, stills, in_use) for c in match_clips()]
    start = [
        solve.unpack_camera((solve.pack_camera(a) + solve.pack_camera(b)) / 2, a)
        for a, b in zip(true, near(true), strict=True)
    ]  # five pixels, which the search around the first cameras still reaches
    solved = match_solve.solved(seen[:2], start)
    monkeypatch.setattr(match_solve, "solved", lambda *_: solved)
    found = match_solve.solution(seen[:2], seen[2:], start)
    world = np.array([[0, 0, 3.0], [-4, 9, 1], [3, -8, 2]])
    for camera, reference in zip(found["cameras"], true, strict=True):
        error = camera.project(world)[0] - reference.project(world)[0]
        assert np.abs(error).max() < 1.0
    held = found["report"]["held_out"]
    assert held["clips"] == ["match_003/clip_002"]
    for after, before in zip(
        held["after"]["ball_px"], held["before"]["ball_px"], strict=True
    ):
        assert after[0] < 0.6 < before[0]
    assert sorted(found["off"]) == ["clip_000", "clip_001", "clip_002"]
    with pytest.raises(ValueError, match="cannot check the cameras"):
        match_solve.solution(seen[:2], seen[1:], start)
    # The ball in 3D is read with the clocks in use, not with the solved ones.
    other = [replace(s, view_frame=in_use + [[0], [1], [0], [0]]) for s in seen]
    with pytest.raises(ValueError, match="clocks that are 1.0. frames off"):
        match_solve.solution(other[:2], other[2:], start)


def test_held_out_clip_needs_the_clock(clips: list[Clip], rig: solve.Rig) -> None:
    held = clips[2]
    error = solve.leave_one_out(rig.cameras, solve.aligned(rig, held))
    assert np.nanmedian(error) < 1.0
    unsynced = solve.leave_one_out(rig.cameras, held.uv)
    assert np.nanmedian(unsynced) > 2 * np.nanmedian(error)


def test_points_keep_gaps_and_drop_blunders(clips: list[Clip], rig: solve.Rig) -> None:
    held = clips[2]
    for base in (0, 2):
        result, error = ball3d.reconstruct(rig, held, base)
        first: Array = held.start[base] + np.arange(FRAMES, dtype=float)
        t = (CLOCKS[base].inverse(first) - held.start[0]) / FPS
        distance = np.linalg.norm(result.positions - ball(t, 2), axis=1)
        assert np.median(distance[result.valid]) < 0.05
        assert result.valid.mean() > 0.9
        assert not result.positions[~result.valid].any()
        # cam2 is wrong here by 114 px; it must not be used even where others agree.
        assert not result.inliers[2, 58:64][error[2, 58:64] > 50].any()
        gap = np.isfinite(solve.aligned(rig, held, base)).all(-1).sum(0) < 2
        assert (result.reasons[gap] == PointRejection.INSUFFICIENT_VIEWS).all()


def test_two_missing_views_stay_missing(clips: list[Clip], rig: solve.Rig) -> None:
    track = clips[2].uv.copy()
    track[1:, 20:30] = np.nan
    lost = Clip(clips[2].name, clips[2].start, track, (), ())
    result, _ = ball3d.reconstruct(rig, lost, 0)
    assert not result.valid[21:29].any()
    assert (result.reasons[21:29] == PointRejection.INSUFFICIENT_VIEWS).all()


def test_refuses_to_fit_without_scale_or_common_views(clips: list[Clip]) -> None:
    empty = [tuple(a[:20] for a in view) for view in true_paint()]
    with pytest.raises(ValueError, match="too little court paint"):
        solve.fit(clips[:2], {"video_000": empty}, disturbed())
    with pytest.raises(ValueError, match="own court paint"):
        solve.fit(clips[:2], {}, disturbed())
    track = clips[0].uv.copy()
    track[2] = np.nan
    blind = Clip(clips[0].name, clips[0].start, track, (), ())
    with pytest.raises(ValueError, match="three observed"):
        solve.fit([blind], {"video_000": true_paint()}, disturbed())


def test_resample_never_crosses_a_gap() -> None:
    uv = np.array([[0.0, 0], [2, 4], [np.nan, np.nan], [8, 8]])
    found = solve.resample(uv, np.array([-0.5, 0.25, 1.0, 1.5, 2.5, 3.0, 3.1]))
    np.testing.assert_allclose(found[[1, 2, 5]], [[0.5, 1], [2, 4], [8, 8]])
    assert np.isnan(found[[0, 3, 4, 6]]).all()


def test_only_observed_annotations_count() -> None:
    row = '{"frame_index": %d, "point": %s}'
    point = '{"kind": "%s", "xy_native": [3.5, 7.0]}'
    lines = [
        (row % (0, point % "observed")).encode(),
        (row % (1, point % "interpolated")).encode(),
        (row % (2, "null")).encode(),
    ]
    uv = observed(lines, 3)
    assert uv[0].tolist() == [3.5, 7.0] and np.isnan(uv[1:]).all()
    with pytest.raises(ValueError, match="every frame"):
        observed(lines[1:], 3)


@pytest.mark.parametrize("index", [0, 2])
def test_paint_offsets_find_the_lines_and_not_the_net(index: int) -> None:
    """The image is drawn by one camera and searched from another about 2 px off."""
    true = true_cameras()[index]
    vector = solve.pack_camera(true)
    vector[3] += 0.002
    search = solve.unpack_camera(vector, true)
    offset = paint.measure(court(true), search, 8.0)
    uv, normal = paint.curve(search)
    expected = ((true.project(paint.court_paint()[0])[0] - uv) * normal).sum(1)
    seen = np.isfinite(offset)
    assert seen.mean() > 0.4
    assert np.abs(expected[seen]).max() > 1
    assert np.quantile(np.abs(offset - expected)[seen], 0.95) < 0.5
    assert not seen[paint.near_tape(search, uv, 8.0)].any()


def test_every_clip_is_held_out_once_per_scope() -> None:
    empty: Array = np.empty((3, 0, 2))
    clips = [
        Clip(f"{r}/clip_{i:03d}", (0, 0, 0), empty, (), ())
        for r, n in zip(RECORDINGS, (12, 21, 24), strict=True)
        for i in range(n)
    ]
    jobs = validate.jobs()
    assert len({j.name for j in jobs}) == len(jobs)
    for scope, recordings in (("recording", 57), ("session", 33), ("all", 57)):
        held = [
            c.name
            for j in jobs
            if j.name.startswith(scope) and j.fold is not None
            for c in clips
            if c.recording in j.test and c.name in validate.fold_of(clips, j.fold)
        ]
        assert len(held) == len(set(held)) == recordings
    for job in (j for j in jobs if j.transfer):
        assert not set(job.train) & set(job.test)


def test_gravity_and_bounce_are_read_from_the_path() -> None:
    """A dropped ball: 9.81 m/s2 between bounces, whose centre height is the radius."""
    t = np.arange(200) / FPS
    period = 1.1
    hop = np.mod(t + 0.3, period)
    z = 0.033 + 0.5 * 9.81 * hop * (period - hop)
    path = np.stack([0 * t, 3 * t, z], -1)
    valid: NDArray[np.bool_] = np.ones(200, bool)
    falls = checks.slow_falls(path, valid)
    np.testing.assert_allclose(falls, -9.81, atol=0.01)
    heights = checks.bounce_heights(path, valid)
    assert len(heights) == 3 and max(heights) < 0.12
    lifted = checks.bounce_heights(path + [0, 0, 0.4], valid)
    np.testing.assert_allclose(lifted, np.array(heights) + 0.4, atol=1e-6)


def test_pooled_paint_leaves_out_the_omitted_line_and_rare_samples() -> None:
    world, line = paint.court_paint()
    shape = (3, len(world))
    offsets = np.stack([np.full(shape, v) for v in (1.0, 2.0, 9.0)])
    offsets[1:, 0, 0] = np.nan  # one clip of three saw this sample of cam0
    names = ["a", "b", "c"]
    normal: Array = np.broadcast_to([0.0, 1.0], (*shape, 2)).copy()
    measured = paint.Paint(
        np.zeros((*shape, 2)), normal, dict(zip(names, offsets, strict=True))
    )
    kept = ~np.isin(line, paint.KINDS["service"])
    pooled = measured.pool(names, omit="service")
    assert [len(w) for w, _, _ in pooled] == [kept.sum() - 1, kept.sum(), kept.sum()]
    points, pixel, _ = pooled[1]
    np.testing.assert_array_equal(points, world[kept])
    np.testing.assert_array_equal(pixel, np.tile([0.0, 2.0], (kept.sum(), 1)))


@pytest.mark.parametrize("index", [0, 2])
def test_line_error_in_metres_is_positive_outward(index: int) -> None:
    """Paint 5 cm inside the regulation court: the regulation line lies 5 cm outside."""
    camera = true_cameras()[index]
    world, line = paint.court_paint()
    uv, normal = paint.curve(camera)
    inside = world - 0.05 * np.sign(world.round(6)) * [1, 1, 0]
    error = ((uv - camera.project(inside)[0]) * normal).sum(1)
    metres = error / report.pixels_per_metre(camera, normal)
    edge = line != "centre_service"
    np.testing.assert_allclose(metres[edge], 0.05, atol=0.012)
