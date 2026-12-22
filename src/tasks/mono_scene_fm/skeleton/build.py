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
from ..generate_dataset.inputs import SCALE, SOURCE_SIZE, resize_pixels
from .slots import VERSION, assign, supplement
from .tracks import View

CALIBRATION = "static_video_shared / camera-local Court14 pinhole, canonical K,R,t from inputs; white lines include test clips"


def build_view(source: VideoInputs, row: Row, checkpoint: Path, output: Path) -> Row:
    view = View(source, row)
    table = source.read(row)
    frame = table["frame"]
    affine = np.diag([*SCALE, 1])
    affine[:2, 2] = (SCALE - 1) * 0.5
    camera = PinholeCamera(
        row["camera"], np.linalg.solve(affine, table["K"]), table["R"], table["t"]
    )
    box, idx, kp, raw_box, raw_rows, used = view.candidates(camera, checkpoint)
    sampled = idx[:, frame]
    xy, ok = ground_footpoints(
        box[:, frame], sampled >= 0, camera, SOURCE_SIZE[1], FootpointConfig()
    )
    rows, choices = assign(sampled, xy, ok)
    raw = raw_rows[:, frame]
    raw_xy, raw_valid = ground_footpoints(
        raw_box[:, frame], raw >= 0, camera, SOURCE_SIZE[1], FootpointConfig()
    )
    rows, choices["added"] = supplement(rows, raw, used[:, frame], raw_xy, raw_valid)
    selected = np.zeros((*rows.shape, 17, 3), kp.dtype)
    selected[rows >= 0] = kp[rows[rows >= 0]]
    uv, score = selected[..., :2], selected[..., 2]
    valid = (
        (rows[..., None] >= 0)
        & (score >= 0.15)
        & ((uv >= 0) & (uv < SOURCE_SIZE)).all(-1)
    )
    path = output / row["file"]
    np.savez_compressed(
        path,
        frame=frame,
        rows=rows,
        uv=np.where(valid[..., None], resize_pixels(uv), 0).astype(np.float32),
        score=np.where(valid, score.clip(0, 1), 0).astype(np.float32),
        valid=valid,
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
