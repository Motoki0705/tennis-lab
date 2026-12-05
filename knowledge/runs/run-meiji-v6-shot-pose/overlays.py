"""Make local camera overlays for the fixed V6 examples in the run record."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from measure import cameras_for, json_file, load_scene, projections

from src.utils.schema.player import COCO17_SKELETON

CASES = (
    ("clip_016", "e021"),
    ("clip_016", "e025"),  # forehand, same player and point
    ("clip_034", "e012"),
    ("clip_026", "e035"),  # backhand, same player
    ("clip_068", "e007"),
    ("clip_050", "e014"),  # forehand volley, same player
    ("clip_035", "e039"),
    ("clip_058", "e021"),  # backhand volley, same player
    ("clip_064", "e010"),
    ("clip_064", "e013"),  # smash, same player and point
    ("clip_063", "e003"),  # missing lower-body points
    ("clip_022", "e018"),  # knee timing sensitivity
)
VIDEOS = {("clip_016", "e025"), ("clip_063", "e003")}
TILE = (312, 220)
OBSERVED = (24, 189, 255)
PROJECTED = (248, 220, 72)
BALL = (194, 93, 252)
EDGES = [(i, j) for i, j in COCO17_SKELETON if min(i, j) >= 5]


def label(image, message, xy):
    cv2.putText(
        image,
        message,
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (248, 247, 244),
        1,
        cv2.LINE_AA,
    )


def draw_pose(image, uv, valid, color):
    coords = np.rint(uv).astype(int)
    for i, j in EDGES:
        if valid[i] and valid[j]:
            cv2.line(image, tuple(coords[i]), tuple(coords[j]), color, 2, cv2.LINE_AA)
    for joint in np.flatnonzero(valid & (np.arange(len(valid)) >= 5)):
        cv2.circle(image, tuple(coords[joint]), 2, color, -1, cv2.LINE_AA)


def crop_for(projected, measured, mask_3d, mask_2d, shape):
    points = np.concatenate((projected[5:][mask_3d[5:]], measured[5:][mask_2d[5:]]))
    if not len(points):
        return np.array([0, 0]), np.array([shape[1], shape[0]])
    center = np.median(points, axis=0)
    height = min(shape[0], max(180, round(float(np.ptp(points[:, 1])) * 2.65)))
    width = min(shape[1], round(height * TILE[0] / TILE[1]))
    dims = np.array([width, height])
    origin = np.clip(
        np.rint(center - dims / 2).astype(int), 0, np.array(shape[:2][::-1]) - dims
    )
    return origin, dims


def camera_frames(
    root, camera_entry, case, arrays, metadata, camera, projection, frames
):
    path = root / camera_entry["path"]
    name = camera_entry["camera_id"]
    view = metadata["camera_ids"].index(name)
    actor, anchor = case["player_index"], case["frame"]
    measured, visible, projected, front, residual, _ = (
        column[actor, view] for column in projection
    )
    valid_3d = arrays["player_kp_3d_vis"][actor] & front
    ball_uv, ball_front = camera.project(arrays["ball_3d"])
    width, height = int(arrays["width"]), int(arrays["height"])
    origin, size = crop_for(
        projected[anchor],
        measured[anchor],
        valid_3d[anchor],
        visible[anchor],
        (height, width),
    )
    scale = np.array(TILE) / size
    x, y = origin
    w, h = size
    wanted = set(frames)
    result = {}
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if (
            not capture.isOpened()
            or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != int(arrays["num_frames"])
            or not np.isclose(
                capture.get(cv2.CAP_PROP_FPS), float(arrays["fps"]), atol=1e-3
            )
            or not capture.set(cv2.CAP_PROP_POS_FRAMES, min(frames))
        ):
            raise ValueError(
                f"Media and SceneResult timelines cannot be aligned for {path.name}"
            )
        for frame in range(min(frames), max(frames) + 1):
            ok, img = capture.read()
            if (
                not ok
                or img.shape[:2] != (height, width)
                or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1
            ):
                raise ValueError(f"Could not read {name} at exact frame {frame}")
            if frame not in wanted:
                continue
            tile = cv2.resize(
                img[y : y + h, x : x + w], TILE, interpolation=cv2.INTER_AREA
            )
            draw_pose(
                tile, (measured[frame] - origin) * scale, visible[frame], OBSERVED
            )
            draw_pose(
                tile, (projected[frame] - origin) * scale, valid_3d[frame], PROJECTED
            )
            if arrays["ball_3d_valid"][frame] and ball_front[frame]:
                xy = np.rint((ball_uv[frame] - origin) * scale).astype(int)
                cv2.circle(tile, tuple(xy), 5, BALL, 2, cv2.LINE_AA)
            cv2.rectangle(tile, (0, 0), (TILE[0], 26), (22, 25, 30), -1)
            pairs = (visible[frame] & valid_3d[frame])[5:]
            fit = (
                f"median {np.median(residual[frame, 5:][pairs]):.1f}px"
                if pairs.any()
                else "median n/a"
            )
            label(tile, f"{name}  f{frame}  pairs {pairs.sum()}/12  {fit}", (7, 17))
            result[frame] = tile
    finally:
        capture.release()
    return result


def header(text, width):
    image = np.full((52, width, 3), (22, 25, 30), np.uint8)
    label(image, text, (10, 19))
    label(
        image,
        "Amber 2D observation    Cyan projected 3D joints    Pink ball projection",
        (10, 39),
    )
    return image


def render(root, item, case, out):
    arrays, metadata = load_scene(root, item)
    cameras = cameras_for(metadata)
    projection = projections(arrays, metadata, cameras)
    fps, anchor = float(arrays["fps"]), case["frame"]
    samples = [anchor + round(offset * fps) for offset in (-0.15, 0.0, 0.10)]
    key = (item["clip_id"].split("/")[-1], case["source_event_id"])
    window = list(range(anchor - round(0.19 * fps), anchor + round(0.15 * fps) + 1))
    requested = window if key in VIDEOS else samples
    frames = [
        camera_frames(
            root,
            entry,
            case,
            arrays,
            metadata,
            cameras[entry["camera_id"]],
            projection,
            requested,
        )
        for entry in item["cameras"]
    ]
    top = header(
        f"{key[0]} {key[1]} / {case['shot_type']} / {case['outcome_evidence']} / contact f{anchor}",
        TILE[0] * len(frames),
    )
    stem = "_".join(key)
    image = np.vstack(
        [top, *(np.hstack([view[frame] for view in frames]) for frame in samples)]
    )
    if not cv2.imwrite(str(out / f"{stem}.png"), image):
        raise RuntimeError(f"Could not write overlay {stem}")
    if key in VIDEOS:
        writer = cv2.VideoWriter(
            str(out / f"{stem}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / 4,
            (top.shape[1], top.shape[0] + TILE[1]),
        )
        try:
            if not writer.isOpened():
                raise RuntimeError(f"Could not encode local overlay {stem}")
            for frame in window:
                writer.write(
                    np.vstack([top, np.hstack([view[frame] for view in frames])])
                )
        finally:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6-dir", type=Path, required=True)
    parser.add_argument("--shots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    items = {
        item["clip_id"]: item
        for item in json_file(args.v6_dir / "manifest.json")["clips"]
    }
    rows = {
        (row["clip"].split("/")[-1], row["source_event_id"]): row
        for row in json_file(args.shots)["rows"]
    }
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    for key in CASES:
        row = rows[key]
        render(args.v6_dir, items[row["clip"]], row, args.output)
    print(f"Rendered {len(CASES)} camera sheets and {len(VIDEOS)} slow-motion overlays")
