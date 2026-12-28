"""Both ball inputs of the match, detected again in the lens-free videos.

``i935`` is the detector on the whole 1920x1080 picture (highest peak, E012). ``a1024``
runs the same weights on 1024 px crops around the path of those peaks (E020). The
detector was trained on video_002 and its epoch was chosen on video_000, so only
video_001 measures how well it works on this court. ``--part`` reads the inputs of all
matches in the same way.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeAlias

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from src.tasks.ball_detection.inference import BallDetectionPredictor
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs
from ..ball import hires, hires_run
from ..ball.build import select
from ..ball.hires import Peaks, detect, owners, path, points
from ..ball.hires_run import blocks, checksum, load_model
from ..ball.hires_score import at_times
from ..ball.store import CHECKPOINT, THRESHOLD
from ..features.inputs import FilmedInputs, Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays
from .inputs import MeijiInputs

Array: TypeAlias = NDArray[Any]
METHODS = dict(i935="full", a1024="a1024")


def identity(row: Row, inputs: str) -> dict[str, str]:
    code = [file_sha256(Path(str(m.__file__))) for m in (hires, hires_run)]
    return dict(
        video_sha256=row["media_sha256"],
        input_sha256=row["sha256"],
        inputs_sha256=inputs,
        checkpoint_sha256=CHECKPOINT,
        code_sha256=sha256("".join(code).encode()).hexdigest(),
    )


def peaks(
    model: BallDetectionPredictor, video: Path, count: int, method: str, track: Array
) -> Peaks:
    result = Peaks.empty(count)
    owner = owners(count)
    for first, stop, frames in blocks(video, owner, 0):
        part = detect(model, method, frames, track, owner[first:stop], first)
        for target, values in zip(result, part, strict=True):
            target[first:stop] = values
    return result


def detect_view(model: BallDetectionPredictor, video: Path, count: int) -> Arrays:
    """Every raw peak of both methods and the path through the crop peaks."""
    whole = peaks(model, video, count, METHODS["i935"], np.zeros((count, 4)))
    track = points(whole, path(whole))
    near = peaks(model, video, count, METHODS["a1024"], track)
    data = {
        f"{name}_{key}": value
        for name, found in (("i935", whole), ("a1024", near))
        for key, value in found._asdict().items()
    }
    return dict(data, a1024_dp=points(near, path(near)))


def load_view(file: Path, meta: dict[str, str], count: int) -> Arrays:
    with np.load(file, allow_pickle=False) as archive:
        data = dict(archive)
    if data.pop("sha256").item() != checksum(data) or any(
        data.pop(k).item() != v for k, v in meta.items()
    ):
        raise ValueError(f"Ball detections of other inputs: {file}")
    for name in METHODS:
        Peaks(*(data[f"{name}_{k}"] for k in Peaks._fields)).check(count)
    return data


def run(
    source: FilmedInputs,
    rows: Iterable[Row],
    checkpoint: Path,
    output: Path,
    prior: Path | None,
    device: str = "cuda",
) -> None:
    """One file per view. Complete views of an earlier attempt are checked and copied."""
    output.mkdir(parents=True, exist_ok=True)
    model = load_model(checkpoint, device)
    for row in rows:
        target, count = output / row["file"], row["num_frames"]
        meta = identity(row, source.manifest_sha)
        if target.exists():
            load_view(target, meta, count)
            continue
        if prior is not None and (prior / row["file"]).exists():
            data = load_view(prior / row["file"], meta, count)
        else:
            data = detect_view(model, source.video(row).verify(), count)
        data = {**{k: np.asarray(v) for k, v in meta.items()}, **data}
        pending = target.with_suffix(".tmp")
        with pending.open("wb") as handle:
            np.savez(handle, **data, sha256=checksum(data))
        pending.replace(target)
        print(row["file"], count, flush=True)


def ball_points(data: Arrays, frame: Array, method: str) -> Array:
    """[F, 4] x, y in 768x448, score, presence. The rules of the two match versions."""
    if method == "a1024":
        return at_times(data["a1024_dp"], frame)
    return select(data["i935_uv"], data["i935_score"], data["i935_valid"], frame)


def build(source: MeijiInputs, detections: Path, method: str, output: Path) -> str:
    rows = []
    with publish(output) as pending:
        for row in source.rows:
            table = source.read(row)
            raw = detections / row["file"]
            meta = identity(row, source.manifest_sha)
            data = load_view(raw, meta, row["num_frames"])
            found = ball_points(data, table["frame"], method)
            file = pending / row["file"]
            np.savez(file, frame=table["frame"], pts=table["pts"], points=found)
            rows.append(
                dict(
                    file=row["file"],
                    sha256=file_sha256(file),
                    input_sha256=row["sha256"],
                    detection_sha256=file_sha256(raw),
                    detected=int(found[:, 3].sum()),
                )
            )
        save_json(
            dict(
                schema_version=1,
                method=method,
                inputs_sha256=source.manifest_sha,
                checkpoint_sha256=CHECKPOINT,
                examples=rows,
            ),
            pending / "manifest.json",
        )
        digest: str = file_sha256(pending / "manifest.json")
        store = MeijiBalls(source, pending, digest=digest, method=method)
        for row in source.rows:
            store.read(row, source.read(row))
    return digest


class MeijiBalls:
    """The interface of BallStore."""

    def __init__(
        self, source: MeijiInputs, directory: Path, *, digest: str, method: str
    ):
        self.directory, self.digest = directory, digest
        manifest = FileRef(directory / "manifest.json", digest).read_json()
        rows = manifest["examples"]
        if (
            manifest["schema_version"] != 1
            or manifest["method"] != method
            or method not in METHODS
            or manifest["inputs_sha256"] != source.manifest_sha
            or manifest["checkpoint_sha256"] != CHECKPOINT
            or [r["file"] for r in rows] != [r["file"] for r in source.rows]
        ):
            raise ValueError("Incompatible Meiji ball version")
        # The path of a1024 already decides presence, including weak peaks.
        self.min_score = THRESHOLD if method == "i935" else 0.0
        self.records = {r["file"]: r for r in rows}

    def read(self, row: Row, table: Arrays) -> torch.Tensor:
        record = self.records[row["file"]]
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as data:
            frame, pts, found = data["frame"], data["pts"], data["points"]
        seen = found[:, 3] == 1
        if (
            record["input_sha256"] != row["sha256"]
            or not np.array_equal(frame, table["frame"])
            or not np.array_equal(pts, table["pts"])
            or found.shape != (row["frames"], 4)
            or found.dtype != np.float32
            or not np.isfinite(found).all()
            or found[~seen].any()
            or np.any((found[seen, 2] < self.min_score) | (found[seen, 2] > 1))
            or np.any((found[:, :2] < -0.5) | (found[:, :2] >= IMAGE_SIZE))
        ):
            raise ValueError(f"{row['file']}: invalid ball points")
        return torch.from_numpy(found)


def detect_all(source: FilmedInputs, rows: list[Row], args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(source, rows, args.checkpoint, args.output, args.prior_output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("detect", "build"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--videos", type=Path, help="detect")
    parser.add_argument("--checkpoint", type=Path, help="detect")
    parser.add_argument("--trial", action="store_true", help="detect: three clips")
    parser.add_argument(
        "--part", help="detect: these clips of the inputs of all matches"
    )
    parser.add_argument("--prior-output", type=Path, help="detect: earlier attempt")
    parser.add_argument("--detections", type=Path, help="build")
    parser.add_argument("--method", choices=tuple(METHODS), help="build")
    args = parser.parse_args()
    if args.part is not None:
        if args.command != "detect" or args.trial:
            parser.error("--part belongs to detect, without --trial")
        chosen = AllMatchInputs(args.inputs, args.videos, part=args.part)
        detect_all(chosen, chosen.rows, args)
        return
    source = MeijiInputs(args.inputs, args.videos)
    if args.command == "build":
        print(build(source, args.detections, args.method, args.output))
        return
    detect_all(source, source.trial() if args.trial else source.rows, args)


if __name__ == "__main__":
    main()
