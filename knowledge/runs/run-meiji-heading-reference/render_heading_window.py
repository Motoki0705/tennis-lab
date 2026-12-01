"""Render the four views and the heading evidence on their original frame grid."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import av
import cv2
import numpy as np
from render_diagnostics import (
    BACK,
    FINAL,
    MESH,
    MUTED,
    OBSERVED,
    SKELETON,
    SOURCE,
    TILE_H,
    TILE_W,
    camera_tile,
    chart,
    crop_window,
    label,
    validate_input_video,
    xy_pixel,
)
from study import read_json

from src.tennis_scene.evaluation.body_placement.heading import HeadingReason
from src.tennis_scene.evaluation.body_placement.replay import PlacementClip
from src.tennis_scene.visualization.rendering.smpl_court import (
    load_smpl_joint_regressor,
    smpl_vertices_to_court,
)
from src.utils.checksum import dual_sha256
from src.utils.video.reader import RandomAccessVideoReader
from src.utils.video.writer import VideoWriter

CLIP_ID = "video_000/clip_012"
PLAYER_ID = 3
ENDPOINTS = (781, 787)
WIDTH, HEIGHT = 3 * TILE_W, 830
HEADER = 58
RAW_POSE = (117, 207, 116)
MISSING = (144, 137, 245)
PAIR_LABELS = ("shoulders", "hips", "eyes", "ears")


def degrees(angle: float) -> float | None:
    return float(np.rad2deg(angle)) if np.isfinite(angle) else None


def display_angle(value: float | None) -> str:
    return f"{value:+.1f} deg" if value is not None else "--"


def row_evidence(
    data: dict[str, np.ndarray], p: int, t: int, source_starts: np.ndarray
) -> dict:
    row = (p, t)
    view_pairs = np.argwhere(data["reference_lr_swap_suspect"][row])
    refs = {}
    for name, prefix in (
        ("combined", "reference"),
        ("hip", "reference_hip"),
        ("shoulder", "reference_shoulder"),
    ):
        confidence = data[f"{prefix}_heading_face_confidence"][row]
        refs[name] = {
            "angle_deg": degrees(data[f"{prefix}_heading_rad"][row]),
            "reason": HeadingReason(int(data[f"{prefix}_heading_reason"][row])).name,
            "support_views": int(data[f"{prefix}_heading_support_views"][row]),
            "face_coco17": data[f"{prefix}_heading_face_keypoints"][row].tolist(),
            "face_confidence": [
                float(value) if np.isfinite(value) else None for value in confidence
            ],
        }
    widths = [data[f"reference_{pair}_width_m"][row] for pair in ("hip", "shoulder")]
    return {
        "frame": int(data["frame"][t]),
        "time_s": float(data["time_s"][t]),
        "raw_player_id": int(data["player_ids"][p]),
        "body_segment_id": int(data["body_segment_id"][row]),
        "original_camera_frames": (source_starts + data["frame"][t]).tolist(),
        "source_rows": data["source_rows"][row].tolist(),
        "published_front_deg": degrees(data["published_v5_mesh"][row]),
        "replay_front_deg": degrees(data["replay_r_final"][row]),
        "d0_reference_deg": degrees(data["d0_heading"][row]),
        "reference": refs,
        "hip_shoulder_width_m": [
            float(width) if np.isfinite(width) else None for width in widths
        ],
        "id_ambiguous": bool(data["id_ambiguous"][row]),
        "frame_ambiguous": bool(data["frame_ambiguous"][row]),
        "reference_strong": bool(data["reference_heading_strong"][row]),
        "score_mask": bool(data["heading_score_mask"][row]),
        "swap_pairs_tested": int(data["reference_lr_swap_tested"][row].sum()),
        "swaps": [
            f"{data['camera_ids'][view]} {PAIR_LABELS[pair]}"
            for view, pair in view_pairs
        ],
    }


def draw_quality(canvas: np.ndarray, row: dict) -> None:
    left = 2 * TILE_W + 20
    label(canvas, "Court heading", (left, HEADER + 25), scale=0.72)
    label(canvas, "Estimate", (left, HEADER + 53), color=MUTED)
    label(
        canvas,
        f"Published mesh    {display_angle(row['published_front_deg'])}",
        (left, HEADER + 79),
        color=FINAL,
    )
    label(
        canvas,
        f"Replay R_final     {display_angle(row['replay_front_deg'])}",
        (left, HEADER + 102),
    )
    label(
        canvas,
        f"D0 reference      {display_angle(row['d0_reference_deg'])}",
        (left, HEADER + 125),
        color=MUTED,
    )
    label(canvas, "Primary reference", (left, HEADER + 160), color=MUTED)
    for offset, (name, color) in enumerate(
        zip(("combined", "hip", "shoulder"), (OBSERVED, SOURCE, SKELETON), strict=True)
    ):
        item = row["reference"][name]
        y = HEADER + 185 + 56 * offset
        label(
            canvas,
            f"{name.capitalize():<10} {display_angle(item['angle_deg']):>10}    {item['support_views']} views",
            (left, y),
            color=color,
        )
        if item["reason"] == "VALID":
            detail = "Nose / L ear / R ear: " + " / ".join(
                f"{score:.2f}" for score in item["face_confidence"]
            )
        else:
            detail = item["reason"].replace("_", " ").lower()
        label(canvas, detail, (left, y + 21), color=MUTED, scale=0.49)

    widths = [
        f"{100 * width:.1f} cm" if width is not None else "--"
        for width in row["hip_shoulder_width_m"]
    ]
    label(
        canvas, f"Hip / shoulder width  {widths[0]} / {widths[1]}", (left, HEADER + 352)
    )
    swaps = ", ".join(row["swaps"]) or "none flagged"
    label(
        canvas,
        f"2D swap  {swaps} ({row['swap_pairs_tested']} tested)",
        (left, HEADER + 379),
        color=MISSING if row["swaps"] else MUTED,
        scale=0.48,
    )
    label(
        canvas,
        f"Strong {int(row['reference_strong'])}    Scores {int(row['score_mask'])}    ID / frame ambiguous {int(row['id_ambiguous'])} / {int(row['frame_ambiguous'])}",
        (left, HEADER + 406),
        scale=0.48,
    )
    label(canvas, "Current frame overlays", (left, HEADER + 451), color=MUTED)
    for i, (name, color) in enumerate(
        (
            ("Cached 2D pose", RAW_POSE),
            ("Measured 3D joints", SKELETON),
            ("Published mesh", MESH),
        )
    ):
        label(canvas, name, (left, HEADER + 475 + i * 20), color=color, scale=0.48)


def render_window(
    benchmark: Path,
    record: dict,
    clip: PlacementClip,
    data: dict[str, np.ndarray],
    player: int,
    body_models: Path,
    output: Path,
) -> dict:
    first, last = ENDPOINTS
    start, stop = last - 36, last + 37
    window = slice(start, stop)
    metadata = read_json(
        benchmark / record["clip_json"]["path"], record["clip_json"]["sha256"]
    )
    source_starts = np.asarray(
        [camera["source_frame_start"] for camera in metadata["cameras"]]
    )
    paths = [benchmark / view["path"] for view in record["cameras"]]
    receipts = {
        view["camera_id"]: validate_input_video(
            path, sha256=view["sha256"], fps=record["fps"], frames=record["frames"]
        )
        for view, path in zip(record["cameras"], paths, strict=True)
    }
    saved = clip.read_saved_placement()
    if saved.vertices_local is None:
        raise ValueError("Pinned clip_012 mesh is missing")
    regressor = load_smpl_joint_regressor(
        body_models / "gvhmr/smpl_neutral_J_regressor.pt"
    )
    meshes = smpl_vertices_to_court(
        saved.vertices_local[player : player + 1, window],
        saved.global_orient[player : player + 1, window],
        saved.position[player : player + 1, window],
        saved.yaw[player : player + 1, window],
        regressor,
    )[0]
    raw, visibility = (
        data["observations_px"][player],
        data["observation_visibility"][player],
    )
    crops = [
        crop_window(raw[window, v], visibility[window, v], clip.source.size)
        for v in range(len(paths))
    ]
    series = tuple(
        (name, np.rad2deg(data[key][player, window]), color)
        for name, key, color in (
            ("Published", "published_v5_mesh", FINAL),
            ("Combined", "reference_heading_rad", OBSERVED),
            ("Hip", "reference_hip_heading_rad", SOURCE),
            ("Shoulder", "reference_shoulder_heading_rad", SKELETON),
        )
    )
    video, poster = (
        output / "clip-012-heading-reference.mp4",
        output / "clip-012-frame-787.png",
    )
    fps = clip.source.fps / 4
    with ExitStack() as stack:
        readers = [stack.enter_context(RandomAccessVideoReader(path)) for path in paths]
        writer = stack.enter_context(VideoWriter(video, fps=fps, crf=20))
        for offset, frame in enumerate(range(start, stop)):
            r = (player, frame)
            row = row_evidence(data, player, frame, source_starts)
            canvas = np.full((HEIGHT, WIDTH, 3), BACK, np.uint8)
            label(
                canvas, "clip_012   Far-court player   Raw ID 3", (18, 26), scale=0.75
            )
            label(
                canvas,
                f"Clip frame {frame}   {row['time_s']:.3f} s   Body segment {row['body_segment_id']}   1/4 speed",
                (18, 47),
                color=MUTED,
            )
            mesh = (
                meshes[offset] if data["export_mesh_valid"][r] else meshes[offset, :0]
            )
            for v, (reader, camera, crop) in enumerate(
                zip(readers, clip.cameras, crops, strict=True)
            ):
                tile = camera_tile(
                    reader.read(frame),
                    camera,
                    crop,
                    data["measured_joints_court_m"][r],
                    data["measured_joints_valid"][r],
                    mesh,
                    PLAYER_ID,
                    v == data["source_view"][player],
                )
                x, y, w, h = crop
                uv = xy_pixel(
                    (raw[frame, v, visibility[frame, v]] - [x, y])
                    * [TILE_W / w, TILE_H / h]
                )
                for point in uv:
                    cv2.circle(tile, tuple(point), 2, RAW_POSE, -1, cv2.LINE_AA)
                row_id = row["source_rows"][v]
                state = f"2D row {row_id}" if row_id >= 0 else "2D observation missing"
                label(
                    tile,
                    f"{row['original_camera_frames'][v]}   {state}",
                    (239 if row_id < 0 else 302, 19),
                    color=MISSING if row_id < 0 else MUTED,
                    scale=0.44,
                )
                top, left = HEADER + (v // 2) * TILE_H, (v % 2) * TILE_W
                canvas[top : top + TILE_H, left : left + TILE_W] = tile
            draw_quality(canvas, row)
            chart(
                canvas,
                (65, 646, WIDTH - 28, 778),
                series,
                (-180, 180),
                offset,
                last - start,
                wrap=True,
                title="Physical front on court (deg)",
            )
            start_x = round(
                65 + (WIDTH - 28 - 65) * (first - start) / (stop - start - 1)
            )
            cv2.line(canvas, (start_x, 646), (start_x, 778), MISSING, 1, cv2.LINE_AA)
            label(
                canvas,
                f"Window {start}-{stop - 1}   |   Evidence endpoints {first} and {last}",
                (65, 804),
                color=MUTED,
                scale=0.50,
            )
            writer.write_frame(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            if frame == last and not cv2.imwrite(str(poster), canvas):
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
                "Rendered H.264 view grid has the wrong dimensions or frame count"
            )
        if not np.isclose(float(stream.average_rate), fps, rtol=0, atol=1e-9):
            raise ValueError("Rendered view grid has the wrong playback speed")
    return {
        "video": video.name,
        "sha256": dual_sha256(video),
        "bytes": video.stat().st_size,
        "frames": stop - start,
        "fps": fps,
        "window_half_open": [start, stop],
        "camera_pts": receipts,
        "evidence_rows": [
            row_evidence(data, player, f, source_starts)
            for f in range(first - 2, last + 3)
        ],
    }
