"""Convert completed E020 a1024 tracks to pinned 30 Hz ball inputs."""

import argparse
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.dataset import publish
from .hires import highest, path, points
from .hires_run import identity, read
from .hires_score import at_times
from .hires_seed import SEED_SHA
from .store import CHECKPOINT, DP_CONFIG, DP_VERSION


def convert(source: VideoInputs, row: Row, raw: Path, dest: Path) -> Row:
    meta = identity("a1024", source.video(row), row)
    digest = file_sha256(raw)
    peaks, data = read(raw, meta, row["num_frames"])
    if (
        meta["config_sha256"] != DP_CONFIG
        or len(peaks.score) != row["num_frames"]
        or data.keys()
        != meta.keys() | {"frame", "scores", "uv_px", "valid", "dp", "top"}
        or data["dp"].dtype != np.float32
        or not np.array_equal(data["dp"], points(peaks, path(peaks)))
        or not np.array_equal(data["top"], highest(peaks))
        or file_sha256(raw) != digest
    ):
        raise ValueError(f"Incomplete or inconsistent a1024 track: {raw}")
    table = source.read(row)
    frame = table["frame"]
    np.savez(dest, frame=frame, pts=table["pts"], points=at_times(data["dp"], frame))
    return dict(
        file=row["file"],
        sha256=file_sha256(dest),
        input_sha256=row["sha256"],
        video_sha256=meta["video_sha256"],
        detection_sha256=digest,
    )


def build(source: VideoInputs, val: Path, train: Path | None, output: Path) -> str:
    directories = {"val": val}
    if train is not None:
        directories["train"] = train
    for split, directory in directories.items():
        expected = {r["file"] for r in source.rows if r["split"] == split}
        actual = {p.name for p in directory.iterdir()}
        if actual != expected:
            raise ValueError(
                f"{split}: missing {expected - actual}, extra {actual - expected}"
            )
    with publish(output) as pending:
        rows = [
            convert(
                source,
                row,
                directories[row["split"]] / row["file"],
                pending / row["file"],
            )
            for row in source.rows
            if row["split"] in directories
        ]
        save_json(
            dict(
                version=DP_VERSION,
                val_only=train is None,
                inputs_sha256=INPUT_SHA,
                checkpoint_sha256=CHECKPOINT,
                seed_sha256=SEED_SHA,
                config_sha256=DP_CONFIG,
                examples=rows,
            ),
            pending / "manifest.json",
        )
    digest: str = file_sha256(output / "manifest.json")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--val", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path)
    mode.add_argument(
        "--val-only", action="store_true", help="Audit only, never for training"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(VideoInputs(args.data), args.val, args.train, args.output))
