"""Condense held-out errors and independent physical checks into one JSON document."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.schema.court import net_height_at_x

from .ball3d import CONFIG
from .checks import paint_error, saved_cameras
from .lens import Array, LensCamera
from .observe import load_still
from .paint import KINDS, Paint, court_paint, tape_height
from .solve import Rig, aligned, leave_one_out, triangulate
from .source import CAMERAS, RECORDINGS, Clip
from .validate import FOLDS, SESSION

# Half of the white band (5-6.35 cm): the image stripe centre lies below the net top.
HALF_TAPE = 0.03
FILE_FRAMES = 63600  # every camera splits its file here; video_000 follows video_001


def quantiles(values: Array) -> dict[str, float | int]:
    seen = np.abs(values[np.isfinite(values)])
    if not len(seen):
        return dict(n=0)
    median, p90 = (float(np.quantile(seen, q)) for q in (0.5, 0.9))
    return dict(n=len(seen), median=median, p90=p90)


def spread(values: Array) -> dict[str, float | int]:
    """Signed values: the centre shows a bias, the outer quantiles its reliability."""
    if not len(values):
        return dict(n=0)
    p10, median, p90 = (float(np.quantile(values, q)) for q in (0.1, 0.5, 0.9))
    return dict(n=len(values), p10=p10, median=median, p90=p90)


def ball_table(errors: Sequence[Array]) -> dict[str, Any]:
    error = np.concatenate(errors)
    by_camera = {c: quantiles(error[:, i]) for i, c in enumerate(CAMERAS)}
    return dict(all=quantiles(error), **by_camera)


def paint_table(errors: Sequence[Array]) -> dict[str, Any]:
    error = np.stack(errors)
    return {c: quantiles(error[:, i]) for i, c in enumerate(CAMERAS)}


def physics(rows: Iterable[tuple[Array, Array]]) -> dict[str, Any]:
    pairs = list(rows)
    return dict(
        bounce_height_m=spread(np.concatenate([b for b, _ in pairs])),
        fall_mps2=spread(np.concatenate([f for _, f in pairs])),
    )


def read(directory: Path, names: Iterable[str]) -> dict[str, Array]:
    result: dict[str, Array] = {}
    for name in names:
        with np.load(directory / f"{name}.npz", allow_pickle=False) as doc:
            if result.keys() & doc.keys():
                raise ValueError(f"{name}: a clip was held out twice")
            result |= dict(doc)
    return result


def held_out(directory: Path, clips: Sequence[Clip]) -> dict[str, Any]:
    """Tables per scope and recording. Every clip appears once in every scope."""
    folds = range(FOLDS)
    scopes = dict(
        recording=[f"recording-{r}-{k}" for r in RECORDINGS for k in folds],
        session=[f"session-{k}" for k in folds],
        all=[f"all-{k}" for k in folds],
        transfer=[f"transfer-{r}" for r in RECORDINGS],
    )
    result: dict[str, Any] = {}
    for scope, files in scopes.items():
        data = read(directory, files)
        for recording in SESSION if scope == "session" else RECORDINGS:
            own = [c.name for c in clips if c.recording == recording]
            result.setdefault(scope, {})[recording] = dict(
                ball_px=ball_table([data[f"{n}|ball"] for n in own]),
                paint_px=paint_table([data[f"{n}|paint"] for n in own]),
                **physics((data[f"{n}|bounce"], data[f"{n}|fall"]) for n in own),
                clips={n: quantiles(data[f"{n}|ball"]) for n in own},
            )
        if scope == "recording":
            center = np.stack([data[f"{file}|center"] for file in files])
            spread_m = center.reshape(-1, FOLDS, len(CAMERAS), 3).std(1).max(0)
            # Folds share most clips, so their spread is scaled as a jackknife.
            result["center_se_m"] = (np.sqrt(FOLDS - 1) * spread_m).tolist()
    return result


def pixels_per_metre(camera: LensCamera, normal: Array) -> Array:
    """Image motion along ``normal`` when a paint sample moves outward on the court."""
    world, line = court_paint()
    across = np.array([name.endswith(("baseline", "service")) for name in line])
    across &= line != "centre_service"
    outward = np.zeros_like(world)
    outward[across, 1] = np.sign(world[across, 1])
    outward[~across, 0] = np.where(world[~across, 0] < 0, -1, 1)
    step = camera.project(world + 0.01 * outward)[0] - camera.project(world)[0]
    return np.asarray((step * normal).sum(1) / 0.01)


def omitted_lines(
    directory: Path, rigs: Mapping[str, Rig], paint: Paint
) -> dict[str, Any]:
    """One kind of line predicted from the others: regulation minus seen position."""
    result: dict[str, Any] = {}
    for kind in KINDS:
        for recording, rig in rigs.items():
            data = read(directory, [f"omit-{kind}-{recording}"])
            error = np.stack([e for name, e in data.items() if name.endswith("|paint")])
            rows = {}
            for i, camera in enumerate(CAMERAS):
                scale = pixels_per_metre(rig.cameras[i], paint.normal[i])
                outward = error[:, i] / scale
                rows[camera] = dict(
                    px=quantiles(error[:, i]),
                    outward_m=spread(outward[np.isfinite(outward)]),
                )
            result.setdefault(kind, {})[recording] = rows
    return result


def saved(root: Path, directory: Path, clips: Sequence[Clip], paint: Paint) -> dict:
    """The per-clip pinhole calibration as stored, against held-out shared cameras.

    Both sides use the same clips. The stored version was used without any time shift.
    """
    ours = read(
        directory, [f"recording-{r}-{k}" for r in RECORDINGS for k in range(FOLDS)]
    )
    result = {}
    for recording in RECORDINGS:
        rows: dict[str, list[Array]] = {}
        names, centers = [], []
        for clip in (c for c in clips if c.recording == recording):
            cameras = saved_cameras(root, clip.name)
            if cameras is None:
                continue
            names.append(clip.name)
            centers.append([c.pinhole.center for c in cameras])
            rows.setdefault("ball", []).append(leave_one_out(cameras, clip.uv))
            rows.setdefault("paint", []).append(paint_error(cameras, paint, clip.name))
        result[recording] = dict(
            clips=len(names),
            saved=dict(
                ball_px=ball_table(rows["ball"]), paint_px=paint_table(rows["paint"])
            ),
            shared=dict(
                ball_px=ball_table([ours[f"{n}|ball"] for n in names]),
                paint_px=paint_table([ours[f"{n}|paint"] for n in names]),
            ),
            # Fixed cameras should not move between clips.
            saved_center_sd_m=np.std(centers, 0).tolist(),
        )
    return result


def tape(rigs: Mapping[str, Rig], work: Path, clips: Sequence[Clip]) -> dict[str, Any]:
    """Seen minus regulation net tape height (m). The net was never used in a fit.

    cam2 is left out: it sees far court lines right behind the tape and mixes them up.
    """
    result: dict[str, Any] = {}
    for recording, rig in rigs.items():
        own = [c.name for c in clips if c.recording == recording]
        for camera, lens in zip(CAMERAS[:2], rig.cameras[:2], strict=True):
            images = [load_still(work, name, camera) for name in own]
            for x in (-3.0, -1.0, 1.0, 3.0):  # beside the vertical centre strap
                seen = np.array([tape_height(image, lens, x) for image in images])
                expected = net_height_at_x(x) - HALF_TAPE
                row = spread((seen - expected)[np.isfinite(seen)])
                result.setdefault(recording, {}).setdefault(camera, {})[f"x={x:g}"] = (
                    row
                )
    return result


def geometry(rigs: Mapping[str, Rig]) -> dict[str, Any]:
    result = {}
    for recording, rig in rigs.items():
        center = np.stack([c.pinhole.center for c in rig.cameras])
        pairs = {
            f"{CAMERAS[i]}-{CAMERAS[j]}": float(np.linalg.norm(center[i] - center[j]))
            for i, j in ((0, 1), (0, 2), (1, 2))
        }
        result[recording] = dict(
            height_m=dict(zip(CAMERAS, center[:, 2].tolist(), strict=True)),
            distance_m=pairs,
        )
    return result


def continuity(rigs: Mapping[str, Rig]) -> dict[str, float]:
    """Clock of video_001 carried into the next file, minus that file's own clock.

    The two recordings share no clip, so agreement confirms offset and drift alike.
    """
    first, second = (rigs[r].clocks[r] for r in SESSION[::-1])
    frame = np.array([second[0].origin])
    carried = [c(frame + FILE_FRAMES) - FILE_FRAMES for c in first]
    return {
        name: float((a - b(frame))[0])
        for name, a, b in zip(CAMERAS[1:], carried[1:], second[1:], strict=True)
    }


def pairs(rigs: Mapping[str, Rig], clips: Sequence[Clip]) -> dict[str, Any]:
    """Distance (m) from the three-view point when only two views are used."""
    result: dict[str, Any] = {}
    for use in ((0, 1), (0, 2), (1, 2)):
        distance = []
        for clip in clips:
            rig = rigs[clip.recording]
            uv = aligned(rig, clip)
            uv = uv[:, np.isfinite(uv).all((0, 2))]
            points = triangulate(rig.cameras, uv, range(len(CAMERAS)), steps=6)
            limit = CONFIG.points.max_reprojection_px
            seen = np.stack([c.project(points)[0] for c in rig.cameras])
            agree = np.linalg.norm(seen - uv, axis=-1).max(0) <= limit
            pair = triangulate(rig.cameras, uv, use, steps=6)
            distance.append(np.linalg.norm(pair - points, axis=1)[agree])
        result["+".join(CAMERAS[i] for i in use)] = quantiles(np.concatenate(distance))
    return result
