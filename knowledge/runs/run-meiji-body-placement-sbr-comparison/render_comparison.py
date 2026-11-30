"""Render synchronized four-camera comparisons from the CPU replay meshes."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from fixed_inputs import PROTOCOL, read_json, write_json

from src.tennis_scene.evaluation.body_placement.replay import open_placement_clip
from src.tennis_scene.visualization.pose_comparison.rendering import (
    Poses,
    TrackMark,
    draw_poses,
)
from src.utils.checksum import dual_sha256
from src.utils.video.writer import VideoWriter

TILE_WIDTH, TILE_HEIGHT = 360, 202
WIDTH, HEADER, ROW_LABEL, PLOTS = 4 * TILE_WIDTH, 46, 25, 176
BACKGROUND = (24, 26, 27)
FOREGROUND = (232, 232, 232)
MUTED = (168, 168, 168)
MEASURED = (93, 211, 239)
COLORS = ((225, 166, 110), (151, 220, 140), (229, 149, 220), (120, 179, 241))


def label(
    image: np.ndarray,
    text: str,
    xy: tuple[int, int],
    color: tuple[int, int, int] = FOREGROUND,
    size: float = 0.48,
) -> None:
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def timestamps(
    path: Path, camera: dict[str, Any], fps: float, frames: int
) -> tuple[np.ndarray, str]:
    if dual_sha256(path) != camera["sha256"]:
        raise ValueError(f"Source media checksum changed for {path}")
    with av.open(str(path)) as stream_file:
        (stream,) = stream_file.streams.video
        if (
            stream.frames != frames
            or stream.time_base is None
            or stream.average_rate is None
        ):
            raise ValueError(f"Incomplete source timeline for {path}")
        if not np.isclose(float(stream.average_rate), fps, rtol=0.0, atol=1e-9):
            raise ValueError(f"Source media FPS changed for {path}")
        pts = np.sort(
            np.array(
                [
                    packet.pts
                    for packet in stream_file.demux(stream)
                    if packet.pts is not None
                ],
                dtype=np.int64,
            )
        )
        if (
            pts.size != frames
            or not np.all(np.diff(pts) > 0)
            or not np.allclose(
                (pts - pts[0]) * float(stream.time_base),
                np.arange(frames) / fps,
                atol=float(stream.time_base),
                rtol=0.0,
            )
        ):
            raise ValueError(f"Unexpected source PTS at {path}")
        return pts, str(stream.time_base)


def read_window(container: av.container.InputContainer, pts: np.ndarray) -> Any:
    (stream,) = container.streams.video
    stream.codec_context.thread_count = 1
    container.seek(int(pts[0]), backward=True, stream=stream)
    decoded = iter(container.decode(stream))
    for expected in pts:
        for frame in decoded:
            if frame.pts is None:
                raise ValueError("Decoded camera frame has no PTS")
            if frame.pts < expected:
                continue
            if frame.pts != expected:
                raise ValueError(
                    f"Decoded camera PTS {frame.pts} skips expected sample {expected}"
                )
            yield frame.to_ndarray(format="bgr24")
            break
        else:
            raise ValueError(f"Camera decode ended before PTS {expected}")


def crop_for(
    camera: Any, measured: np.ndarray, valid: np.ndarray, size: tuple[int, int]
) -> tuple[int, int, int, int]:
    points, front = camera.project(measured)
    visible = points[front & valid & np.isfinite(points).all(axis=-1)]
    width, height = size
    if not len(visible):
        return 0, 0, width, height
    lo, hi = np.quantile(visible, (0.02, 0.98), axis=0)
    center = (lo + hi) * 0.5
    span = hi - lo
    ratio = TILE_WIDTH / TILE_HEIGHT
    w = int(min(width, max(width * 0.26, 1.65 * span[0], 1.65 * span[1] * ratio)))
    h = int(min(height, w / ratio))
    x = int(np.clip(center[0] - w / 2, 0, width - w))
    y = int(np.clip(center[1] - h / 2, 0, height - h))
    return x, y, w, h


def tile(
    image: np.ndarray,
    camera: Any,
    crop: tuple[int, int, int, int],
    joints: np.ndarray,
    visible: np.ndarray,
    mesh: np.ndarray,
    player: int,
    color: tuple[int, int, int],
    source: bool,
) -> np.ndarray:
    x, y, w, h = crop
    panel: np.ndarray = np.asarray(
        cv2.resize(
            image[y : y + h, x : x + w],
            (TILE_WIDTH, TILE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
    )
    scale = np.array([TILE_WIDTH / w, TILE_HEIGHT / h])
    if mesh.size:
        uv, front = camera.project(mesh)
        uv = (uv - [x, y]) * scale
        inside = (
            front
            & np.isfinite(uv).all(axis=1)
            & (uv >= 0).all(axis=1)
            & (uv < [TILE_WIDTH, TILE_HEIGHT]).all(axis=1)
        )
        xy = uv[inside].astype(np.int32)
        occupancy: np.ndarray = np.zeros((TILE_HEIGHT, TILE_WIDTH), np.uint8)
        occupancy[xy[:, 1], xy[:, 0]] = 255
        occupancy = cv2.dilate(occupancy, np.ones((3, 3), dtype=np.uint8))
        contours, _ = cv2.findContours(
            occupancy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        affected = occupancy != 0
        panel[affected] = (panel[affected] * 0.79 + np.array(color) * 0.21).astype(
            np.uint8
        )
        cv2.drawContours(panel, contours, -1, color, 1, cv2.LINE_AA)
    uv, front = camera.project(joints)
    show = (front & visible)[None]
    mark = TrackMark(f"ID {player}", MEASURED, True, False, "")
    poses = Poses(
        joints[None].astype(np.float32), show, (player,), "", np.array([False]), (mark,)
    )
    draw_poses(panel, np.nan_to_num(((uv - [x, y]) * scale)[None]), show, poses)
    cv2.rectangle(panel, (0, 0), (TILE_WIDTH, 21), BACKGROUND, -1)
    label(
        panel,
        camera.camera_id + ("  GVHMR source" if source else ""),
        (8, 15),
        size=0.43,
    )
    return panel


def plot(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    title: str,
    traces: list[tuple[np.ndarray, tuple[int, int, int]]],
    limits: tuple[float, float],
    current: int,
    selected: tuple[int, int],
    *,
    wrapped: bool = False,
) -> None:
    left, top, right, bottom = rect
    low, high = limits
    xs = np.linspace(left, right, traces[0][0].size)
    cv2.rectangle(
        canvas,
        (int(xs[selected[0]]), top),
        (int(xs[selected[1]]), bottom),
        (42, 42, 42),
        -1,
    )
    label(canvas, title, (left, top - 10))
    for tick in np.linspace(low, high, 3):
        y = round(bottom - (tick - low) / (high - low) * (bottom - top))
        cv2.line(canvas, (left, y), (right, y), (64, 64, 64))
        label(canvas, f"{tick:g}", (left - 39, y + 5), MUTED, 0.4)
    for values, color in traces:
        ys = bottom - (np.clip(values, low, high) - low) / (high - low) * (bottom - top)
        valid = np.isfinite(values)
        connect = valid[:-1] & valid[1:]
        if wrapped:
            connect &= np.abs(np.diff(values)) <= 180
        for point in np.flatnonzero(connect):
            cv2.line(
                canvas,
                (round(xs[point]), round(ys[point])),
                (round(xs[point + 1]), round(ys[point + 1])),
                color,
                2,
                cv2.LINE_AA,
            )
    marker = int(xs[current])
    cv2.line(canvas, (marker, top), (marker, bottom), FOREGROUND)


def window_video(
    window: dict[str, Any],
    cases: list[str],
    pin: dict[str, Any],
    replay: Path,
    benchmark: Path,
    output: Path,
    *,
    orientation_at_s1: bool = False,
) -> dict[str, Any]:
    name = window["clip"]
    record = pin["clips"][name]
    clip = open_placement_clip(
        benchmark / record["scene"]["path"], scene_sha256=record["scene"]["sha256"]
    )
    receipt = read_json(replay / name / "report.json")
    data = {}
    for case in cases:
        relative = f"{case}/{window['id']}.npz"
        path = replay / name / relative
        if dual_sha256(path) != receipt["files_sha256"][relative]:
            raise ValueError(f"Shot geometry changed at {path}")
        with np.load(path, allow_pickle=False) as archive:
            data[case] = dict(archive)
    base = data[cases[0]]
    frames = base["frame"]
    for shot in data.values():
        if not np.array_equal(shot["frame"], frames) or not np.array_equal(
            shot["measured"], base["measured"], equal_nan=True
        ):
            raise ValueError(
                "Candidate and baseline use different video frames or observations"
            )
    player, fps = window["player"], record["fps"]
    source = clip.recovered.bodies[
        list(clip.people.grouped.identities).index(player)
    ].camera_id
    height = HEADER + len(cases) * (ROW_LABEL + TILE_HEIGHT) + PLOTS
    height += height % 2
    start = window["start"] - int(frames[0])
    end = window["stop"] - 1 - int(frames[0])
    destination = output / f"{window['id']}.mp4"
    timeline = {}
    with ExitStack() as stack:
        camera_frames = []
        crops = []
        for camera, entry in zip(clip.cameras, record["cameras"], strict=True):
            if camera.camera_id != entry["camera_id"]:
                raise ValueError("Render and manifest camera order disagree")
            path = benchmark / entry["path"]
            pts, time_base = timestamps(path, entry, fps, record["frames"])
            timeline[camera.camera_id] = {
                "sha256": entry["sha256"],
                "time_base": time_base,
                "first_pts": int(pts[frames[0]]),
                "last_pts": int(pts[frames[-1]]),
            }
            stream = stack.enter_context(av.open(str(path)))
            camera_frames.append(read_window(stream, pts[frames]))
            crops.append(
                crop_for(
                    camera, base["measured"], base["measured_valid"], clip.store.size
                )
            )
        writer = stack.enter_context(VideoWriter(destination, fps=fps / 2.0, crf=21))
        for index, images in enumerate(zip(*camera_frames, strict=True)):
            canvas: np.ndarray = np.full((height, WIDTH, 3), BACKGROUND, dtype=np.uint8)
            label(
                canvas,
                f"{window['id']}   ID {player}   Frame {frames[index]}   {frames[index] / fps:.3f} s   Half speed",
                (14, 25),
                size=0.62,
            )
            label(canvas, "Yellow: measured 3D skeleton", (1110, 25), MEASURED)
            steps = [(base["source_step_deg"], MUTED)]
            headings = []
            for row, (case, color) in enumerate(
                zip(cases, COLORS[: len(cases)], strict=True)
            ):
                shot = data[case]
                top = HEADER + row * (ROW_LABEL + TILE_HEIGHT)
                condition = (
                    f"{case} x S1"
                    if orientation_at_s1
                    else ("B0 / S0" if case == "S0" else case)
                )
                description = f"{condition}    root {int(shot['root_valid'][index])}    mesh {int(shot['mesh_valid'][index])}    root code {shot['root_reason'][index]}"
                if np.isfinite(shot["correction_rad"][index]):
                    description += f"    correction yaw {np.rad2deg(shot['correction_rad'][index]):.1f} deg"
                label(canvas, description, (14, top + 17), color)
                top += ROW_LABEL
                mesh = (
                    shot["vertices_court_m"][index]
                    if shot["mesh_valid"][index]
                    else shot["vertices_court_m"][index, :0]
                )
                for column, (camera, image, crop) in enumerate(
                    zip(clip.cameras, images, crops, strict=True)
                ):
                    canvas[
                        top : top + TILE_HEIGHT,
                        column * TILE_WIDTH : (column + 1) * TILE_WIDTH,
                    ] = tile(
                        image,
                        camera,
                        crop,
                        base["measured"][index],
                        base["measured_valid"][index],
                        mesh,
                        player,
                        color,
                        source == camera.camera_id,
                    )
                steps.append((shot["final_step_deg"], color))
                headings.append((shot["root_axis_azimuth_deg"], color))
            top = height - PLOTS + 34
            plot(
                canvas,
                (52, top, WIDTH // 2 - 16, height - 20),
                "Adjacent SO(3) angle, deg  (gray: GVHMR source)",
                steps,
                (0.0, 180.0),
                index,
                (start, end),
            )
            plot(
                canvas,
                (WIDTH // 2 + 47, top, WIDTH - 16, height - 20),
                "Final root +X axis azimuth, deg",
                headings,
                (-180.0, 180.0),
                index,
                (start, end),
                wrapped=True,
            )
            writer.write_frame(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    with av.open(str(destination)) as encoded:
        (stream,) = encoded.streams.video
        if stream.frames != frames.size or not np.isclose(
            float(stream.average_rate), fps / 2.0, atol=1e-9, rtol=0.0
        ):
            raise ValueError(
                f"Rendered video has an unexpected timeline: {destination}"
            )
    return {
        "window": window,
        "cases": cases,
        **({"solver": "S1"} if orientation_at_s1 else {}),
        "first_frame": int(frames[0]),
        "last_frame": int(frames[-1]),
        "frames": int(frames.size),
        "fps": fps / 2,
        "source_media": timeline,
        "file": destination.name,
        "sha256": dual_sha256(destination),
        "bytes": destination.stat().st_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("input-receipt", "benchmark", "replay", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument(
        "--orientation", choices=("R1", "R2"), nargs="+", default=["R1", "R2"]
    )
    parser.add_argument(
        "--solver", choices=("S1", "S2", "S3"), nargs="+", default=["S1", "S2", "S3"]
    )
    parser.add_argument("--window", action="append")
    parser.add_argument("--s1-orientation", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    protocol = read_json(PROTOCOL)
    windows = [
        entry
        for entry in protocol["windows"]
        if not args.s1_orientation or not entry["id"].startswith("missingness_")
    ]
    if args.window and set(args.window) - {entry["id"] for entry in windows}:
        parser.error("Unknown window")
    pin = read_json(args.input_receipt)
    args.output.mkdir(parents=True, exist_ok=False)
    videos = []
    for window in windows:
        if args.window and window["id"] not in args.window:
            continue
        other = (
            args.solver if window["id"].startswith("missingness_") else args.orientation
        )
        if len(set(other)) != len(other):
            parser.error("Duplicate conditions")
        videos.append(
            window_video(
                window,
                ["B0" if args.s1_orientation else "S0", *other],
                pin,
                args.replay,
                args.benchmark,
                args.output,
                orientation_at_s1=args.s1_orientation,
            )
        )
        print(f"Rendered {window['id']}", flush=True)
    write_json(args.output / "video-receipt.json", videos)
