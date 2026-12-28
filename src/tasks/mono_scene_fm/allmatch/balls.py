"""The 2D ball points of all matches, as one version per detector method.

Three sources with the same detector and the same rules: the version of match_001, the
version of the first three-camera recordings, and the new detections of the other clips
(``result-files`` of the ball jobs). The older points move over only for the same video
at the same frames and times. No annotated or triangulated ball enters.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..ball.store import CHECKPOINT, DP_VERSION, THRESHOLD, BallStore
from ..features.inputs import Row, VideoInputs
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays
from ..multiview.ball2d import METHODS, MeijiBalls, ball_points, identity, load_view
from ..multiview.inputs import MeijiInputs
from .earlier import Earlier
from .inputs import AllMatchInputs, recording_of

VERSION = "allmatch-ball2d-v1"
# The version of match_001 with the same method.
MATCH001 = dict(i935=None, a1024=DP_VERSION)


def check_points(points: np.ndarray, frames: int, method: str) -> bool:
    """The path of a1024 already decides presence, including weak peaks."""
    least = THRESHOLD if method == "i935" else 0.0
    seen = points[:, 3] == 1
    return bool(
        points.shape == (frames, 4)
        and points.dtype == np.float32
        and np.isfinite(points).all()
        and not points[~seen].any()
        and ((points[seen, 2] >= least) & (points[seen, 2] <= 1)).all()
        and ((points[:, :2] >= -0.5) & (points[:, :2] < IMAGE_SIZE)).all()
    )


class Detections:
    """Points of a view from wherever its detector ran."""

    def __init__(
        self,
        source: AllMatchInputs,
        earlier: Earlier,
        match001: Path,
        meiji3: Path,
        new: Sequence[Path],
        method: str,
    ):
        self.source, self.earlier, self.new, self.method = source, earlier, new, method
        self.stores: list[tuple[object, Callable[[Row, Arrays], torch.Tensor]]] = [
            (
                earlier.match001,
                BallStore(earlier.match001, match001, version=MATCH001[method]).read,
            ),
            (
                earlier.meiji3,
                MeijiBalls(
                    earlier.meiji3,
                    meiji3,
                    digest=str(file_sha256(meiji3 / "manifest.json")),
                    method=method,
                ).read,
            ),
        ]

    def read(self, row: Row, table: Arrays) -> tuple[np.ndarray, Row]:
        older = self.earlier.source(row)
        for source, read in self.stores:
            if source is older:
                found = self.earlier.find(row, table)
                points: np.ndarray = read(found.row, found.table).numpy()
                return points, dict(older_input_sha256=found.row["sha256"])
        files = [root / row["file"] for root in self.new]
        files = [file for file in files if file.exists()]
        if len(files) != 1:
            raise ValueError(f"{row['file']}: detected {len(files)} times, expected 1")
        meta = identity(row, self.source.manifest_sha)
        data = load_view(files[0], meta, row["num_frames"])
        return ball_points(data, table["frame"], self.method), dict(
            detection_sha256=file_sha256(files[0])
        )


def build(
    source: AllMatchInputs, rows: Sequence[Row], detections: Detections, output: Path
) -> str:
    examples, method = [], detections.method
    with publish(output) as pending:
        for row in rows:
            table = source.read(row)
            points, origin = detections.read(row, table)
            if not check_points(points, row["frames"], method):
                raise ValueError(f"{row['file']}: invalid ball points")
            file = pending / row["file"]
            np.savez(file, frame=table["frame"], pts=table["pts"], points=points)
            examples.append(
                dict(
                    file=row["file"],
                    sha256=file_sha256(file),
                    input_sha256=row["sha256"],
                    detected=int(points[:, 3].sum()),
                    **origin,
                )
            )
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                method=method,
                checkpoint_sha256=CHECKPOINT,
                inputs_sha256=source.manifest_sha,
                recordings=sorted({recording_of(r["clip"]) for r in rows}),
                examples=examples,
            ),
            pending / "manifest.json",
        )
    return str(file_sha256(output / "manifest.json"))


class AllMatchBalls:
    def __init__(self, source: AllMatchInputs, directory: Path, method: str):
        self.directory = directory.resolve(strict=True)
        self.sha256 = str(file_sha256(self.directory / "manifest.json"))
        self.method = method
        doc = FileRef(self.directory / "manifest.json", self.sha256).read_json()
        if (
            doc["schema_version"] != 1
            or doc["version"] != VERSION
            or doc["method"] != method
            or doc["checkpoint_sha256"] != CHECKPOINT
            or doc["inputs_sha256"] != source.manifest_sha
        ):
            raise ValueError(f"{directory}: not the {method} points of these inputs")
        self.records: dict[str, Row] = {r["file"]: r for r in doc["examples"]}

    def read(self, row: Row, table: Arrays) -> torch.Tensor:
        record = self.records[row["file"]]
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as data:
            frame, pts, points = data["frame"], data["pts"], data["points"]
        if (
            record["input_sha256"] != row["sha256"]
            or not np.array_equal(frame, table["frame"])
            or not np.array_equal(pts, table["pts"])
            or not check_points(points, row["frames"], self.method)
        ):
            raise ValueError(f"{row['file']}: ball points of another input")
        return torch.from_numpy(points)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"), help="match_001")
    parser.add_argument("--meiji3-inputs", type=Path, required=True)
    parser.add_argument("--match001", type=Path, required=True, help="its version")
    parser.add_argument("--meiji3", type=Path, required=True, help="its balls-METHOD")
    parser.add_argument("--detections", type=Path, nargs="*", default=[])
    parser.add_argument("--method", choices=tuple(METHODS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="recordings or clips, for a look")
    args = parser.parse_args()
    source = AllMatchInputs(args.inputs)
    rows = source.rows if args.only is None else source.select(args.only)
    earlier = Earlier(VideoInputs(args.data), MeijiInputs(args.meiji3_inputs))
    detections = Detections(
        source, earlier, args.match001, args.meiji3, args.detections, args.method
    )
    print(build(source, rows, detections, args.output.resolve()))


if __name__ == "__main__":
    main()
