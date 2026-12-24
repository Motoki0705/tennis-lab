"""E016 only. Export the external 2D points used by the scene, without 3D labels."""

import argparse
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.ball_positions import STATES
from src.utils.io import save_json

from ..features.inputs import INPUT_SHA, MATCH, Row, VideoInputs
from ..features.store import example_key
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import SOURCE_SIZE, STEP, resize_pixels, timetable
from ..skeleton.tracks import Component, View
from .store import AI_VERSION

KINDS = ("missing", "observed", "estimated", "interpolated")


def select(
    xy: np.ndarray, present: np.ndarray, status: np.ndarray, frame: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if (
        xy.shape != (len(present), 2)
        or status.shape != present.shape
        or present.dtype != bool
        or not np.isfinite(xy[present]).all()
        or np.any((frame < 0) | (frame >= len(present)))
    ):
        raise ValueError("Invalid AI ball input")
    valid = present & ((xy >= 0) & (xy < SOURCE_SIZE)).all(-1)
    kind: np.ndarray = np.zeros(len(present), np.uint8)
    for name in (
        "observed",
        "estimated",
        "interpolated",
        "candidate_supported",
        "occlusion_estimated",
    ):
        label = name if name in KINDS else "estimated"
        kind[valid & (status == STATES.index(name))] = KINDS.index(label)
    if not np.array_equal(valid, kind != 0):
        raise ValueError("Unknown AI ball position state")
    points: np.ndarray = np.zeros((len(frame), 4), np.float32)
    ok = valid[frame]
    points[ok, :2] = resize_pixels(xy[frame[ok]])
    points[ok, 2:] = 1
    return points, kind[frame]


def build(source: VideoInputs, output: Path) -> None:
    rows = []
    kinds: Row = {}
    with publish(output) as pending:
        for row in source.rows:
            table = source.read(row)
            view = View.of_match(source, row)
            ref = FileRef.from_manifest(
                view.root, view.artifacts["external_ball_positions"]
            )
            component = Component(ref.path, ref.read_json())
            info = component.payload
            n = row["num_frames"]
            expected = timetable(table["pts"][0] + STEP * np.arange(n, dtype=np.int64))
            if (
                component.doc["status"] != "complete"
                or tuple(info["image_size"]) != SOURCE_SIZE
                or any(
                    not np.array_equal(table[k], expected[k])
                    for k in ("frame", "pts", "seconds")
                )
            ):
                raise ValueError("Unexpected AI ball source or timeline")
            annotation = (
                source.data
                / MATCH
                / "ai_annotation/ball_positions"
                / (row["clip"] + ".json")
            )
            FileRef(annotation, info["sha256"]).verify()
            camera = info["camera_ids"].index(row["camera"])
            xy = component.get("uv_px")[camera]
            if len(xy) != n:
                raise ValueError("Incomplete AI ball timeline")
            points, kinds[example_key(row)] = select(
                xy,
                component.get("position_present")[camera],
                component.get("status")[camera],
                table["frame"],
            )
            path = pending / row["file"]
            np.savez(path, frame=table["frame"], pts=table["pts"], points=points)
            rows.append(
                dict(
                    file=path.name,
                    sha256=file_sha256(path),
                    input_sha256=row["sha256"],
                    annotation_sha256=info["sha256"],
                    external_sha256=ref.sha256,
                )
            )
        # Kept out of the per-view NPZs and never opened by the model.
        sidecar = pending / "kinds.npz"
        np.savez(sidecar, **kinds)
        save_json(
            dict(
                version=AI_VERSION,
                inputs_sha256=INPUT_SHA,
                examples=rows,
                kinds=dict(
                    path=sidecar.name, sha256=file_sha256(sidecar), labels=KINDS
                ),
            ),
            pending / "manifest.json",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(VideoInputs(args.data), args.output)
