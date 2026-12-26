"""S5 reads the saved files and independently decodes both full train clips."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from .contacts import Release, Releases, Run, contact_runs, read_overrides
from .dataset import Inputs, example_name, publish
from .inputs import CAMERAS, SOURCE_SIZE, STEP, TIME_BASE, Arrays, resize_pixels
from .scene import Scene, read_scene
from .source import Clip, Match
from .teacher import generate_teacher


def _test_releases(by_clip: dict[str, list[Run]], path: Path) -> None:
    items = []
    for clip, runs in by_clip.items():
        for run in runs:
            items.append(
                Release(
                    clip=clip,
                    serve_id=run.first.source_event_id,
                    serve_frame=run.first.frame,
                    release_frame=run.first.frame,
                    release_before_clip=False,
                    provenance="ai_proposed",
                    ai_proposal=run.first.frame,
                    confidence=0.0,
                    evidence="S5 TEST ONLY. Serve boundaries, no toss annotation.",
                    reviewer=None,
                    timestamp=datetime.now(UTC),
                )
            )
    releases = Releases(
        schema_version=2,
        version="s5-test-only",
        test_only=True,
        created_by="S5",
        items=items,
    )
    path.write_text(releases.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _timing(clip: Clip, camera: str, table: Arrays) -> float:
    with av.open(str(clip.video(camera).verify())) as container:
        (stream,) = container.streams.video
        stream.thread_count = 2
        pts = np.array([frame.pts for frame in container.decode(stream)], np.int64)
    ticks = pts[0] + np.arange(len(table["k"])) * (TIME_BASE // 30)
    stop = pts[-1] + STEP
    nearest = [np.abs(pts - t).argmin() for t in ticks]
    if (
        len(pts) != clip.count
        or not np.all(np.diff(pts) == STEP)
        or not ticks[-1] < stop <= ticks[-1] + TIME_BASE // 30
        or not np.array_equal(nearest, table["frame"])
        or not np.array_equal(pts[nearest], table["pts"])
    ):
        raise ValueError(f"{clip.name}/{camera}: decoded PTS mismatch")
    return float(np.max(np.abs(ticks - table["pts"])) / 60)


def _errors(
    original: PinholeCamera,
    camera: PinholeCamera,
    xyz: NDArray[np.float32],
    canonical_xyz: NDArray[np.float32],
    observed: NDArray[np.float32],
    visible: NDArray[np.bool_],
) -> NDArray[np.float64]:
    raw, front = original.project(xyz)
    projected, after = camera.project(canonical_xyz)
    if not np.array_equal(front, after):
        raise ValueError("Canonicalization changed depth validity")
    use = visible & front
    expected = resize_pixels(raw[use])
    uv = resize_pixels(observed[use] * SOURCE_SIZE)
    errors = np.linalg.norm(projected[use] - uv, axis=-1)
    reference = np.linalg.norm(expected - uv, axis=-1)
    if (
        not use.any()
        or not np.allclose(expected, projected[use], atol=1e-8, rtol=0)
        or not np.allclose(errors, reference, atol=1e-8, rtol=0)
    ):
        raise ValueError(
            f"{camera.camera_id}: projection mismatch or no visible points"
        )
    return np.asarray(errors, dtype=np.float64)


def _summary(errors: NDArray[np.float64]) -> dict[str, float]:
    median, p90 = np.median(errors), np.percentile(errors, 90)
    return dict(median=float(median), p90=float(p90), samples=len(errors))


def _check_scene(
    scene: Scene, inputs: Inputs, output: Path, runs: list[Run]
) -> dict[str, Any]:
    clip, data = scene.clip, scene.arrays
    expected = [[r.first.frame, r.end] for r in runs]
    rows, balls, joints = [], [], []
    for i, camera in enumerate(CAMERAS):
        table = inputs.load(clip, camera)
        shift = _timing(clip, camera, table)
        with np.load(
            output / "teacher" / example_name(clip.name, camera), allow_pickle=False
        ) as z:
            target = dict(z)
        frame = table["frame"]
        active = [any(start <= f <= end for start, end in expected) for f in frame]
        if (
            not np.array_equal(target["ball_weight"], active)
            or not np.array_equal(target["frame"], frame)
            or target["ball_intervals"].tolist() != expected
        ):
            raise ValueError(f"{clip.name}: target alignment or interval mismatch")
        ids = target["player_track_ids"].tolist()
        order = [data["player_track_ids"].tolist().index(t) for t in ids]
        original = clip.camera(camera)
        canonical = PinholeCamera(camera, table["K"], table["R"], table["t"])
        balls.append(
            _errors(
                original,
                canonical,
                data["ball_3d"][frame],
                target["ball_3d"],
                data["ball_uv"][i, frame],
                data["ball_vis"][i, frame],
            )
        )
        joints.append(
            _errors(
                original,
                canonical,
                data["player_kp_3d"][order][:, frame].swapaxes(0, 1),
                target["player_kp_3d"],
                data["human_kp_2d"][order, i][:, frame].swapaxes(0, 1),
                target["player_kp_3d_vis"]
                & (data["human_kp_vis"][order, i][:, frame].swapaxes(0, 1) > 0),
            )
        )
        valid = target["player_smpl_valid"]
        for left, side in ((0, -1), (2, 1)):
            pair = slice(left, left + 2)
            both = np.flatnonzero(valid[:, pair].all(axis=1))
            centers = target["player_position"][:, pair]
            votes = np.where(valid[:, pair], np.sign(centers[..., 1]), 0).sum(axis=0)
            if (
                not len(both)
                or not (votes * side > 0).all()
                or centers[both[0], 0, 0] >= centers[both[0], 1, 0]
            ):
                raise ValueError(f"{clip.name}/{camera}: slot mismatch")
        if (
            not np.array_equal(valid, data["player_smpl_valid"][order][:, frame].T)
            or not np.array_equal(target["player_weight"], valid)
            or not all(
                np.isfinite(target[key]).all()
                for key in ("player_position", "root_6d", "body_6d")
            )
        ):
            raise ValueError(f"{clip.name}: invalid player masks or interpolation")
        rows.append(
            dict(
                camera=camera,
                frames=len(frame),
                max_error_ms=shift,
                track_ids=ids,
                valid_rate=valid.mean(axis=0).tolist(),
                filled=(~valid).sum(axis=0).tolist(),
                intervals=expected,
                ball_px=_summary(balls[-1]),
                coco_px=_summary(joints[-1]),
            )
        )
    return dict(
        clip=clip.name,
        source_frames=clip.count,
        views=rows,
        ball_px=_summary(np.concatenate(balls)),
        coco_px=_summary(np.concatenate(joints)),
    )


def smoke(match: Match, inputs: Inputs, output: Path) -> list[dict[str, Any]]:
    lengths = {
        name: inputs.rows[name, "cam0"]["num_frames"]
        for name, split in match.selected.items()
        if split == "train"
    }
    shortest = min(lengths, key=lambda n: lengths[n])
    if lengths["clip_035"] != max(lengths.values()):
        raise ValueError("Expected clip_035 to be longest")
    overrides, _ = read_overrides(inputs.root.parent, match.selected)
    scenes = [read_scene(match.clip(n)) for n in (shortest, "clip_035")]
    runs = {
        s.clip.name: contact_runs(
            s.clip.name, s.events, overrides.ignored_for(s.clip.name, s.events)
        )
        for s in scenes
    }
    with publish(output) as directory:
        release = directory / "s5-test-only.json"
        _test_releases(runs, release)
        generate_teacher(
            scenes,
            directory,
            inputs,
            release,
            allow_unreviewed_release=True,
            test_only=True,
        )
        report = [
            _check_scene(scene, inputs, directory, runs[scene.clip.name])
            for scene in scenes
        ]
        save_json(report, directory / "s5.json")
    return report
