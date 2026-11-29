"""Render fixed-view S0 diagnosis windows with production mesh placement."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from diagnose import principal_yaw
from src.tennis_scene.evaluation.body_placement.replay import open_placement_clip
from study import dump, read_json

from src.tennis_scene.visualization.pose_comparison.rendering import (
    Poses,
    TrackMark,
    draw_poses,
)
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
    smpl_vertices_to_court,
)
from src.utils.checksum import dual_sha256
from src.utils.video.reader import RandomAccessVideoReader
from src.utils.video.writer import VideoWriter

WIDTH, HEIGHT = 1440, 948
TILE_W, TILE_H = 480, 270
HEADER = 60
CHART_TOP = HEADER + 2 * TILE_H
BACK = (23, 25, 25)
INK = (223, 232, 234)
MUTED = (160, 171, 169)
GRID = (58, 66, 64)
SKELETON = (230, 199, 73)
MESH = (132, 172, 237)
SOURCE = (225, 182, 116)
CORRECTION = (176, 134, 242)
FINAL = (135, 215, 139)
OBSERVED = (74, 217, 230)


def label(
    image: np.ndarray,
    text: str,
    xy: tuple[int, int],
    *,
    color: tuple[int, int, int] = INK,
    scale: float = 0.55,
) -> None:
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def xy_pixel(points: np.ndarray) -> np.ndarray:
    return np.clip(
        np.rint(np.nan_to_num(points, nan=0, posinf=0, neginf=0)), -32768, 32768
    ).astype(np.int32)


def mesh_contour(tile: np.ndarray, points: np.ndarray, valid: np.ndarray) -> None:
    pixels = xy_pixel(points)
    height, width = tile.shape[:2]
    inside = valid & (pixels >= 0).all(axis=1) & (pixels < [width, height]).all(axis=1)
    xy = pixels[inside]
    occupancy = np.zeros((height, width), np.uint8)
    occupancy[xy[:, 1], xy[:, 0]] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    expanded = cv2.dilate(occupancy, kernel)
    contours, _ = cv2.findContours(expanded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tint = np.broadcast_to(np.array(MESH, np.uint8), tile.shape)
    affected = expanded.astype(bool)
    tile[affected] = (0.79 * tile[affected] + 0.21 * tint[affected]).astype(np.uint8)
    cv2.drawContours(tile, contours, -1, MESH, 1, cv2.LINE_AA)


def skeleton(
    tile: np.ndarray,
    pixels: np.ndarray,
    visible: np.ndarray,
    points: np.ndarray,
    identity: int,
) -> None:
    style = TrackMark(f"ID {identity}", SKELETON, True, False, "")
    poses = Poses(
        points[None].astype(np.float32),
        visible[None],
        (identity,),
        "",
        np.array([False]),
        (style,),
    )
    draw_poses(tile, np.nan_to_num(pixels[None]), visible[None], poses)


def crop_window(
    points: np.ndarray, visible: np.ndarray, size: tuple[int, int]
) -> tuple[int, int, int, int]:
    width, height = size
    usable = points[visible & np.isfinite(points).all(axis=-1)]
    if not len(usable):
        return (0, 0, width, height)
    low, high = np.quantile(usable, [0.02, 0.98], axis=0)
    position = (low + high) * 0.5
    space = high - low
    w = int(
        min(
            width, max(width * 0.42, 1.40 * space[0], 1.40 * space[1] * TILE_W / TILE_H)
        )
    )
    h = int(min(height, w * TILE_H / TILE_W))
    x = int(np.clip(position[0] - w / 2, 0, width - w))
    y = int(np.clip(position[1] - h / 2, 0, height - h))
    return x, y, w, h


def camera_tile(
    image: np.ndarray,
    camera: Any,
    crop: tuple[int, int, int, int],
    measured: np.ndarray,
    measured_valid: np.ndarray,
    vertices: np.ndarray,
    identity: int,
    source: bool,
) -> np.ndarray:
    x, y, w, h = crop
    tile = cv2.resize(
        image[y : y + h, x : x + w], (TILE_W, TILE_H), interpolation=cv2.INTER_AREA
    )
    scale = np.array([TILE_W / w, TILE_H / h])
    if len(vertices):
        uv, front = camera.project(vertices)
        mesh_contour(tile, (uv - [x, y]) * scale, front)
    uv, front = camera.project(measured)
    skeleton(tile, (uv - [x, y]) * scale, front & measured_valid, measured, identity)
    cv2.rectangle(tile, (0, 0), (TILE_W, 27), BACK, -1)
    label(tile, camera.camera_id + ("   GVHMR source" if source else ""), (13, 19))
    return tile


def oblique(
    shape: tuple[int, int],
    center: np.ndarray,
    measured: np.ndarray,
    measured_valid: np.ndarray,
    vertices: np.ndarray,
    identity: int,
    observed_heading: np.ndarray,
) -> np.ndarray:
    height, width = shape
    tile = np.full((height, width, 3), BACK, np.uint8)
    cv2.line(tile, (78, 440), (408, 440), GRID, 1, cv2.LINE_AA)
    # A fixed oblique orthographic view of the same court-coordinate points.
    matrix = np.array([[0.87, -0.50, 0.0], [-0.22, -0.38, -0.90]])
    offset = np.array([width // 2, 410])

    def project(xyz: np.ndarray) -> np.ndarray:
        return ((xyz - center) @ matrix.T) * 162 + offset

    if len(vertices):
        projected = project(vertices)
        mesh_contour(tile, projected, np.ones(len(vertices), bool))
    skeleton(tile, project(measured), measured_valid, measured, identity)
    if np.isfinite(observed_heading).all() and measured_valid[[11, 12]].all():
        hip = measured[[11, 12]].mean(axis=0)
        arrow = np.stack([hip, hip + np.r_[observed_heading * 0.65, 0.0]])
        start, end = xy_pixel(project(arrow))
        cv2.arrowedLine(tile, tuple(start), tuple(end), OBSERVED, 2, cv2.LINE_AA)
    label(tile, "3D court view", (18, 23), scale=0.64)
    label(tile, "Measured COCO17", (18, 49), color=SKELETON)
    label(tile, "Published mesh", (178, 49), color=MESH)
    label(
        tile, "Face-signed observation", (18, height - 21), color=OBSERVED, scale=0.50
    )
    return tile


def chart(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    series: tuple[tuple[str, np.ndarray, tuple[int, int, int]], ...],
    yrange: tuple[float, float],
    now: int,
    event: int,
    *,
    wrap: bool,
    title: str,
) -> None:
    left, top, right, bottom = rect
    min_y, max_y = yrange
    t = len(series[0][1])
    x = np.linspace(left, right, t)
    for value in np.linspace(min_y, max_y, 3):
        y = round(bottom - (value - min_y) / (max_y - min_y) * (bottom - top))
        cv2.line(canvas, (left, y), (right, y), GRID, 1)
        label(canvas, f"{value:g}", (left - 47, y + 4), color=MUTED, scale=0.41)
    label(canvas, title, (left, top - 11))
    for index, (name, values, color) in enumerate(series):
        y = bottom - (values - min_y) / (max_y - min_y) * (bottom - top)
        xy = xy_pixel(np.column_stack([x, y]))
        valid = np.isfinite(values)
        continuous = valid[1:] & valid[:-1]
        if wrap:
            continuous &= np.abs(np.diff(values)) <= 180
        for i in np.flatnonzero(continuous):
            cv2.line(canvas, tuple(xy[i]), tuple(xy[i + 1]), color, 2, cv2.LINE_AA)
        label(
            canvas, name, (left + 330 + 165 * index, top - 11), color=color, scale=0.49
        )
    for frame, color in ((event, CORRECTION), (now, INK)):
        xi = int(round(x[frame]))
        cv2.line(canvas, (xi, top), (xi, bottom), color, 1)


def validate_input_video(
    path: Path, *, sha256: str, fps: float, frames: int
) -> dict[str, Any]:
    if dual_sha256(path) != sha256:
        raise ValueError(f"Source video differs from the pinned four-view clip: {path}")
    with av.open(str(path)) as container:
        (stream,) = container.streams.video
        if (
            stream.average_rate is None
            or stream.time_base is None
            or stream.frames != frames
        ):
            raise ValueError(
                f"Source video does not expose the expected complete timeline: {path}"
            )
        if not np.isclose(float(stream.average_rate), fps, rtol=0, atol=1e-9):
            raise ValueError(f"Source video FPS mismatch: {path}")
        # Each pinned MP4 has one presentation timestamp per coded picture.
        pts = np.sort(
            np.array(
                [p.pts for p in container.demux(stream) if p.pts is not None], np.int64
            )
        )
        seconds = (pts - pts[0]) * float(stream.time_base)
        if len(pts) != frames or not np.allclose(
            seconds, np.arange(frames) / fps, rtol=0, atol=float(stream.time_base)
        ):
            raise ValueError(
                f"Source video PTS differ from the stored frame grid: {path}"
            )
        return {
            "time_base": str(stream.time_base),
            "first_pts": int(pts[0]),
            "last_pts": int(pts[-1]),
            "frames": frames,
        }


def render(
    args: argparse.Namespace, name: str, window: dict[str, Any]
) -> dict[str, Any]:
    manifest = read_json(args.manifest, args.manifest_sha256)
    ident = window["clip_id"]
    record = manifest["clips"][ident]
    clip = open_placement_clip(
        args.benchmark / record["scene"]["path"], scene_sha256=record["scene"]["sha256"]
    )
    saved = clip.read_saved_placement()
    if saved.vertices_local is None:
        raise ValueError(f"No saved mesh geometry: {ident}")
    paths = [args.benchmark / camera["path"] for camera in record["cameras"]]
    pts_receipts = {
        view: validate_input_video(
            path, sha256=camera["sha256"], fps=record["fps"], frames=record["frames"]
        )
        for view, path, camera in zip(
            clip.source.camera_ids, paths, record["cameras"], strict=True
        )
    }
    trace = args.traces / Path(ident).name / "stages.npz"
    with np.load(trace, allow_pickle=False) as archive:
        player_ids = archive["player_ids"]
        if str(archive["scene_index_sha256"]) != record["scene"]["sha256"]:
            raise ValueError(f"Wrong trace for {ident}")
        if window["player_id"] is None:
            player = int(np.argmax((archive["saved_root_reason"] == 105).sum(axis=1)))
        else:
            (player,) = np.flatnonzero(player_ids == window["player_id"])
        identity = int(player_ids[player])
        event = int(window["frame"])
        start, stop = max(0, event - 36), min(record["frames"], event + 37)
        raw = {
            key: archive[key][player, start:stop]
            for key in (
                "measured_joints_court_m",
                "measured_joints_valid",
                "source_root_body_to_court",
                "final_root_body_to_court",
                "geometry_heading_xy",
                "yaw_correction_rad",
                "source_step_rad",
                "fit_step_rad",
                "saved_root_reason",
                "saved_root_valid",
                "saved_heading_valid",
                "saved_mesh_valid",
                "observations_px",
                "observation_visibility",
                "body_segment_id",
            )
        }
        source_view = int(archive["source_view"][player])

    asset = manifest["body_assets"]["smpl_smpl_neutral_joint_regressor"]
    regressor_path = args.body_models / asset["relative_path"]
    if dual_sha256(regressor_path) != asset["sha256"]:
        raise ValueError("Renderer changed the body model regressor")
    regressor = load_smpl_joint_regressor(regressor_path)
    selection = slice(start, stop)
    vertices = smpl_vertices_to_court(
        saved.vertices_local[player : player + 1, selection],
        saved.global_orient[player : player + 1, selection],
        saved.position[player : player + 1, selection],
        saved.yaw[player : player + 1, selection],
        regressor,
    )[0]
    measured = raw["measured_joints_court_m"]
    center = np.r_[np.nanmedian(measured[:, :, :2].reshape(-1, 2), axis=0), 0.0]
    if not np.isfinite(center).all():
        raise ValueError(f"No measured centre for {ident} player {identity}")
    crops = [
        crop_window(
            raw["observations_px"][:, view],
            raw["observation_visibility"][:, view],
            clip.source.size,
        )
        for view in range(4)
    ]
    yaw = (
        (
            "GVHMR source",
            np.rad2deg(principal_yaw(raw["source_root_body_to_court"])),
            SOURCE,
        ),
        (
            "Yaw correction",
            np.rad2deg(np.angle(np.exp(1j * raw["yaw_correction_rad"]))),
            CORRECTION,
        ),
        (
            "Final root",
            np.rad2deg(principal_yaw(raw["final_root_body_to_court"])),
            FINAL,
        ),
    )
    step = (
        ("GVHMR source", np.rad2deg(raw["source_step_rad"]), SOURCE),
        ("Final fit", np.rad2deg(raw["fit_step_rad"]), FINAL),
    )

    fps = record["fps"] / 2
    video = args.output / f"{name}.mp4"
    poster = args.output / f"{name}.png"
    with ExitStack() as stack:
        readers = [stack.enter_context(RandomAccessVideoReader(path)) for path in paths]
        writer = stack.enter_context(VideoWriter(video, fps=fps, crf=20))
        for t, frame in enumerate(range(start, stop)):
            canvas = np.full((HEIGHT, WIDTH, 3), BACK, np.uint8)
            mesh = vertices[t] if raw["saved_mesh_valid"][t] else vertices[t, :0]
            label(
                canvas,
                f"{Path(ident).name}   ID {identity}   {name.replace('_', ' ')}",
                (16, 26),
                scale=0.75,
            )
            status = " / ".join(
                str(int(raw[f"saved_{field}_valid"][t]))
                for field in ("root", "heading", "mesh")
            )
            label(
                canvas,
                f"Frame {frame}  |  Segment {raw['body_segment_id'][t]}  |  Root / heading / mesh {status}  |  Root code {raw['saved_root_reason'][t]}  |  Half-speed playback",
                (16, 47),
                color=MUTED,
                scale=0.51,
            )
            for v, (reader, camera) in enumerate(
                zip(readers, clip.cameras, strict=True)
            ):
                tile = camera_tile(
                    reader.read(frame),
                    camera,
                    crops[v],
                    measured[t],
                    raw["measured_joints_valid"][t],
                    mesh,
                    identity,
                    v == source_view,
                )
                y, x = HEADER + (v // 2) * TILE_H, (v % 2) * TILE_W
                canvas[y : y + TILE_H, x : x + TILE_W] = tile
            canvas[HEADER:CHART_TOP, 2 * TILE_W :] = oblique(
                (2 * TILE_H, TILE_W),
                center,
                measured[t],
                raw["measured_joints_valid"][t],
                mesh,
                identity,
                raw["geometry_heading_xy"][t],
            )
            chart(
                canvas,
                (65, CHART_TOP + 41, WIDTH - 26, CHART_TOP + 154),
                yaw,
                (-180, 180),
                t,
                event - start,
                wrap=True,
                title="Root-axis yaw and yaw correction (deg)",
            )
            chart(
                canvas,
                (65, CHART_TOP + 204, WIDTH - 26, HEIGHT - 33),
                step,
                (0, 180),
                t,
                event - start,
                wrap=False,
                title="Adjacent SO(3) angle (deg)",
            )
            label(
                canvas,
                f"Source frames {start} to {stop - 1}   |   Marker at {event}   |   Review candidate",
                (65, HEIGHT - 12),
                color=MUTED,
                scale=0.49,
            )
            writer.write_frame(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            if frame == event and not cv2.imwrite(str(poster), canvas):
                raise OSError(f"Could not write {poster}")

    with av.open(str(video)) as container:
        (stream,) = container.streams.video
        if (stream.codec_context.name, stream.width, stream.height, stream.frames) != (
            "h264",
            WIDTH,
            HEIGHT,
            stop - start,
        ):
            raise ValueError(
                f"Rendered video codec, shape or frame count mismatch: {video}"
            )
        if not np.isclose(float(stream.average_rate), fps, rtol=0, atol=1e-9):
            raise ValueError(f"Rendered video FPS mismatch: {video}")
    return {
        "clip_id": ident,
        "player_id": identity,
        "source_frame": event,
        "window": [start, stop],
        "frames": stop - start,
        "fps": fps,
        "video": video.name,
        "sha256": dual_sha256(video),
        "bytes": video.stat().st_size,
        "poster": poster.name,
        "source_camera_pts": pts_receipts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "manifest", "traces", "windows", "body-models", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    windows = read_json(args.windows)["windows"]
    receipts = {}
    for name, window in windows.items():
        receipts[name] = render(args, name, window)
        print(
            name, receipts[name]["clip_id"], receipts[name]["source_frame"], flush=True
        )
    dump(args.output / "videos.json", receipts)


if __name__ == "__main__":
    main()
