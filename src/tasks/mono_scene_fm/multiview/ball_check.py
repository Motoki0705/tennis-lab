"""How often the 2D ball inputs hit the projected 3D ball, by video, clip and camera.

Counts the times in play at which the 3D ball is valid and inside the picture. The 3D
ball comes from 2D annotations of the three views, so it is not independent truth.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays
from .agreement import totals
from .ball2d import METHODS, MeijiBalls
from .inputs import MeijiInputs
from .source import CAMERAS
from .teacher import ball_arrays, verified

HIT_PX = 8.0
NEAR_PX = 16.0


def projected(row: Row, table: Arrays, ball: Arrays, points: Sequence[Row]) -> Arrays:
    """The 3D ball in 768x448 at this view's instants, and which of them count."""
    camera, frame = CAMERAS.index(row["camera"]), table["frame"]
    teacher = ball_arrays(
        dict(xyz=ball["ball_3d"][camera, frame], valid=ball["valid"][camera, frame]),
        points,
        ball["view_frame"][camera, 0, frame],
        bool(table["half_turn"]),
    )
    view = PinholeCamera(row["camera"], table["K"], table["R"], table["t"])
    uv, front = view.project(teacher["ball_3d"].astype(np.float64))
    inside = ((uv >= 0) & (uv < IMAGE_SIZE)).all(-1)
    return dict(
        uv=uv,
        counted=(teacher["ball_weight"] > 0) & front & inside,
        # The ball was annotated in this very view, so it was visible.
        annotated=ball["observed"][camera, camera, frame],
    )


def count(found: np.ndarray, uv: np.ndarray, counted: np.ndarray) -> dict[str, int]:
    """``found`` is [F, 4]: x, y, score, presence."""
    seen = found[counted, 3] > 0
    error = np.linalg.norm(found[counted, :2] - uv[counted], axis=1)[seen]
    return dict(
        times=int(counted.sum()),
        hit=int((error <= HIT_PX).sum()),
        near=int(((error > HIT_PX) & (error <= NEAR_PX)).sum()),
        far=int((error > NEAR_PX).sum()),
        missing=int((~seen).sum()),
    )


def compare(
    source: MeijiInputs,
    rows: Sequence[Row],
    found: Mapping[str, MeijiBalls],
    balls: Path,
    points: Sequence[Row],
) -> list[Row]:
    tracks, _ = verified(balls)
    result = []
    for row in rows:
        table = source.read(row)
        with np.load(tracks[row["clip"]].verify(), allow_pickle=False) as z:
            ball = dict(z)
        own = [p for p in points if p["clip"].replace("/", "-") == row["clip"]]
        target = projected(row, table, ball, own)
        for method, store in found.items():
            detected = store.read(row, table).numpy()
            for annotated in (True, False):
                counted = target["counted"] & (target["annotated"] == annotated)
                result.append(
                    dict(
                        method=method,
                        video=row["clip"].split("-")[0],
                        clip=row["clip"],
                        camera=row["camera"],
                        view="annotated" if annotated else "not annotated",
                        **count(detected, target["uv"], counted),
                    )
                )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "found", "balls", "points", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = MeijiInputs(args.inputs)
    folders = {m: args.found / f"balls-{m}" for m in METHODS}
    digests = {m: file_sha256(d / "manifest.json") for m, d in folders.items()}
    cases = compare(
        source,
        source.trial() if args.trial else source.rows,
        {
            m: MeijiBalls(source, d, digest=digests[m], method=m)
            for m, d in folders.items()
        },
        args.balls,
        json.loads(args.points.read_bytes()),
    )
    keys = [
        ("method",),
        ("method", "camera"),
        ("method", "view"),
        ("method", "video"),
        ("method", "video", "camera"),
    ]
    summary = [total for key in keys for total in totals(cases, *key)]
    save_json(
        dict(
            found_sha256=digests,
            balls_sha256=file_sha256(args.balls / "manifest.json"),
            points_sha256=file_sha256(args.points),
            hit_px=HIT_PX,
            near_px=NEAR_PX,
            totals=summary,
            cases=cases,
        ),
        args.output,
    )
    for total in summary:
        shares = {
            k: f"{100 * total[k] / total['times']:.1f}%"
            for k in ("hit", "near", "far", "missing")
        }
        print(*(f"{k}={v}" for k, v in {**total, **shares}.items()))


if __name__ == "__main__":
    main()
