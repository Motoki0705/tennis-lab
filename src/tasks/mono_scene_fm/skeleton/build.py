"""Prepare E009 sidecars without reading teacher files or multiview tracks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.tasks.player_association.geometry.footpoints import (
    FootpointConfig,
    ground_footpoints,
)
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import SCALE, SOURCE_SIZE, Arrays, resize_pixels
from .slots import VERSION, Joining, assign, in_image, on_ground, supplement
from .tracks import View

CALIBRATION = "static_video_shared / camera-local Court14 pinhole, canonical K,R,t from inputs; white lines include test clips"


def observe(
    view: View,
    table: Arrays,
    checkpoint: Path,
    *,
    per_side: int = 2,
    joining: Joining = "ground",
) -> tuple[Arrays, Row]:
    """Joints of one camera in canonical slots, and how the slots were chosen."""
    frame = table["frame"]
    affine = np.diag([*SCALE, 1])
    affine[:2, 2] = (SCALE - 1) * 0.5
    camera = PinholeCamera(
        view.camera, np.linalg.solve(affine, table["K"]), table["R"], table["t"]
    )
    box, idx, kp, raw_box, raw_rows, used = view.candidates(camera, checkpoint)
    sampled = idx[:, frame]
    xy, ok = ground_footpoints(
        box[:, frame], sampled >= 0, camera, SOURCE_SIZE[1], FootpointConfig()
    )
    rows, choices = assign(
        sampled,
        xy,
        ok,
        per_side=per_side,
        motion=in_image(box[:, frame]) if joining == "image" else on_ground(xy),
    )
    occupied: list[bool] = [True] * 4
    if per_side == 1:
        occupied = (rows >= 0).any(0).tolist()
        # A player who is never detected keeps the left slot. The record names the side.
        missing = [base for base in (0, 2) if not any(occupied[base : base + 2])]
        for base in missing:
            occupied[base] = True
        choices["undetected_sides"] = [("near", "far")[base // 2] for base in missing]
    raw = raw_rows[:, frame]
    raw_xy, raw_valid = ground_footpoints(
        raw_box[:, frame], raw >= 0, camera, SOURCE_SIZE[1], FootpointConfig()
    )
    rows, choices["added"] = supplement(
        rows,
        raw,
        used[:, frame],
        raw_xy,
        raw_valid,
        occupied=occupied,
        motion=in_image(raw_box[:, frame]) if joining == "image" else on_ground(raw_xy),
    )
    selected = np.zeros((*rows.shape, 17, 3), kp.dtype)
    selected[rows >= 0] = kp[rows[rows >= 0]]
    uv, score = selected[..., :2], selected[..., 2]
    valid = (
        (rows[..., None] >= 0)
        & (score >= 0.15)
        & ((uv >= 0) & (uv < SOURCE_SIZE)).all(-1)
    )
    arrays = dict(
        frame=frame,
        rows=rows,
        uv=np.where(valid[..., None], resize_pixels(uv), 0).astype(np.float32),
        score=np.where(valid, score.clip(0, 1), 0).astype(np.float32),
        valid=valid,
        player_slots=np.array(occupied),
    )
    return arrays, choices


def build_view(source: VideoInputs, row: Row, checkpoint: Path, output: Path) -> Row:
    view = View.of_match(source, row)
    arrays, choices = observe(view, source.read(row), checkpoint)
    del arrays["player_slots"]  # Four players: not part of the match_001 version.
    path = output / row["file"]
    np.savez_compressed(
        path,
        **arrays,
        version=VERSION,
        source_sha256=json.dumps(view.hashes, sort_keys=True),
        calibration=CALIBRATION,
    )
    return dict(
        file=path.name,
        sha256=file_sha256(path),
        choices=choices,
        source_sha256=view.hashes,
    )


def build(source: VideoInputs, checkpoint: Path, output: Path) -> None:
    with publish(output) as pending:
        examples = [build_view(source, row, checkpoint, pending) for row in source.rows]
        save_json(
            dict(
                version=VERSION,
                inputs_sha256=INPUT_SHA,
                calibration=CALIBRATION,
                examples=examples,
            ),
            pending / "manifest.json",
        )
