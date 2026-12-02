"""Render two released scenes over the same four camera frames and court map."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement.heading import physical_heading_rad
from src.tennis_scene.evaluation.body_placement.stages import renderer_rotation
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.pose_comparison.rendering import (
    GUTTER,
    HEADER_H,
    INK,
    MUTED,
    PALETTE,
    Poses,
    TrackMark,
    _camera_tile,
    _contains,
    _court_background,
    _court_pixel,
    _draw_court,
    _label,
    _pixel,
    _project,
)
from src.tennis_scene.visualization.rendering.multiview import sampled_frame_indices
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.video.reader import RandomAccessVideoReader
from src.utils.video.writer import VideoWriter


@dataclass(frozen=True)
class View:
    label: str
    scene: SceneResult
    cameras: tuple[PinholeCamera, ...]

    @cached_property
    def heading(self) -> NDArray[np.float64]:
        return body_heading(self.scene)


def body_heading(scene: SceneResult) -> NDArray[np.float64]:
    assert scene.player_valid is not None
    assert (
        scene.player_smpl_valid is not None and scene.player_heading_valid is not None
    )
    assert scene.smpl_global_orient is not None
    valid = scene.player_valid & scene.player_smpl_valid & scene.player_heading_valid
    rotation = renderer_rotation(scene.player_yaw, scene.smpl_global_orient, valid)
    return physical_heading_rad(rotation, valid)


def body_arrow_tips(
    roots: NDArray[np.floating], angles: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    valid = np.isfinite(angles)
    angle = np.where(valid, angles, 0.0)
    forward = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=-1)
    return roots + 0.65 * np.where(valid[..., None], forward, 0.0), valid


def panel(
    view: View, frame: int, images: tuple[NDArray[np.uint8], ...]
) -> NDArray[np.uint8]:
    scene = view.scene
    marks = scene.metadata["player_identities"]
    assert scene.player_track_ids is not None
    assert scene.player_frame_global_id_index is not None
    assert scene.player_kp_3d is not None and scene.player_kp_3d_vis is not None
    assert scene.player_valid is not None and scene.player_heading_valid is not None
    ids = tuple(int(track) for track in scene.player_track_ids)
    labels = tuple(
        TrackMark(
            f"P{track} " + (str(marks["registry_ids"][slot]) if slot >= 0 else "?"),
            PALETTE[slot] if slot >= 0 else MUTED,
            True,
            False,
            "mix" if row["status"] == "mixed_track" else "",
        )
        for track, slot, row in zip(
            ids,
            scene.player_frame_global_id_index[:, frame],
            marks["per_player"],
            strict=True,
        )
    )
    joints = scene.player_kp_3d[:, frame]
    observed = scene.player_kp_3d_vis[:, frame]
    poses = Poses(joints, observed, ids, "P", np.zeros(len(ids), bool), labels)
    placed = scene.player_valid[:, frame]
    roots = scene.player_position[:, frame]
    tips, heading = body_arrow_tips(roots, view.heading[:, frame])
    arrows = np.stack((roots, tips), axis=1)
    tiles = []
    for image, camera in zip(images, view.cameras, strict=True):
        tile, scale, offset = _camera_tile(image)
        _project(tile, camera, poses, scale, offset)
        pixels, front = camera.project(arrows)
        pixels = pixels * scale + offset
        for slot in np.flatnonzero(placed & front[:, 0]):
            root = _pixel(pixels[slot, 0])
            if _contains(tile, root):
                cv2.circle(tile, root, 3, labels[slot].color, -1, cv2.LINE_AA)
                if heading[slot] and front[slot, 1]:
                    cv2.arrowedLine(
                        tile, root, _pixel(pixels[slot, 1]), labels[slot].color, 2
                    )
        _label(tile, camera.camera_id, (8, 16), INK, 0.43)
        tiles.append(tile)
    court = _court_background()
    slots = np.flatnonzero(placed)
    placed_poses = Poses(
        joints[slots],
        observed[slots],
        tuple(ids[i] for i in slots),
        "P",
        np.zeros(len(slots), bool),
        tuple(labels[i] for i in slots),
        roots[slots, :2],
    )
    assert scene.ball_3d is not None and scene.ball_3d_valid is not None
    ball = scene.ball_3d[frame] if scene.ball_3d_valid[frame] else None
    _draw_court(court, placed_poses, ball)
    for slot in np.flatnonzero(heading):
        root, tip = _court_pixel(roots[slot, :2]), _court_pixel(tips[slot, :2])
        if _contains(court, root):
            cv2.arrowedLine(court, root, tip, labels[slot].color, 2)
    body = np.hstack((np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:]))), court))
    header = np.full((HEADER_H, body.shape[1], 3), (27, 25, 23), np.uint8)
    _label(
        header,
        f"{view.label}   f{frame}   {frame / scene.fps:.3f} s",
        (12, 26),
        INK,
        0.70,
    )
    _label(
        header, "Observed joints  /  Placed roots and headings", (12, 45), MUTED, 0.43
    )
    return np.vstack((header, body))


def render_clip(
    output: Path, videos: tuple[Path, ...], views: tuple[View, View], step: int
) -> int:
    """Encode native, synchronized source frames for the entire clip."""
    scene = views[0].scene
    frames = sampled_frame_indices(
        scene.num_frames, start=0, stop=scene.num_frames, step=step
    )
    with ExitStack() as resources:
        readers = tuple(
            resources.enter_context(RandomAccessVideoReader(path)) for path in videos
        )
        writer = resources.enter_context(
            VideoWriter(output, fps=scene.fps / step, crf=23)
        )
        for frame in frames:
            images = tuple(reader.read(frame) for reader in readers)
            left, right = (panel(view, frame, images) for view in views)
            gap = np.full((left.shape[0], GUTTER, 3), (27, 25, 23), np.uint8)
            writer.write_frame(
                cv2.cvtColor(np.hstack((left, gap, right)), cv2.COLOR_BGR2RGB)
            )
    return len(frames)
