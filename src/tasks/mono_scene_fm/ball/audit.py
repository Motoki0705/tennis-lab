"""CPU diagnostic on frozen inputs. Teachers are only read by this offline stage."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.geometry.triangulation import PinholeCamera

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..features.store import example_key
from ..training.data import read_teacher
from .store import AI_SHA, AI_VERSION, MANIFEST_SHA, BallStore

TEACHER = "9ad169a39899aff4d59b555ebf433364e354fc9b167817829e1be02b553b1cbb"


def summarize(detected: np.ndarray, error: np.ndarray | None) -> Row:
    count = int(detected.sum())
    row = dict(
        frames=len(detected),
        detections=count,
        rate=count / len(detected) if len(detected) else None,
    )
    if error is None:
        return row
    e = error[detected]
    return dict(
        **row,
        median_px=float(np.median(e)) if count else None,
        p90_px=float(np.quantile(e, 0.9)) if count else None,
        over32=int((e > 32).sum()),
        over32_per_detection=float((e > 32).mean()) if count else None,
    )


def audit(
    source: VideoInputs, directory: Path | None = None, *, ai2d: bool = False
) -> Row:
    inputs = BallStore(source, directory, version=AI_VERSION if ai2d else None)
    kinds = {}
    if ai2d:
        info = FileRef(inputs.directory / "manifest.json", AI_SHA).read_json()["kinds"]
        with np.load(
            FileRef.from_manifest(inputs.directory, info).verify(), allow_pickle=False
        ) as z:
            kinds = dict(z)
    teacher = source.inputs.parent / "teacher"
    labels = FileRef(teacher / "manifest.json", TEACHER).read_json()
    if labels["inputs_sha256"] != INPUT_SHA or labels["status"] != "reviewed":
        raise ValueError("Expected reviewed teacher")
    targets = {r["file"]: r for r in labels["examples"]}
    pools: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for row in source.rows:
        table = source.read(row)
        points = inputs.read(row, table).numpy()
        t = read_teacher(teacher, targets[row["file"]], row, table)
        camera = PinholeCamera(row["camera"], table["K"], table["R"], table["t"])
        xyz, ok = t["ball_3d"], t["ball_weight"] > 0
        uv, front = camera.project(xyz)
        if not front[ok].all():
            raise ValueError("Teacher projection behind camera")
        err = np.linalg.norm(uv - points[:, :2], axis=1)
        dist = np.linalg.norm(xyz[:, None, :2] - t["player_position"][..., :2], axis=-1)
        closest = np.where(t["player_smpl_valid"], dist, np.inf).min(1)
        known = np.isfinite(closest)
        groups = dict(
            valid=ok,
            near=ok & (xyz[:, 1] < 0),
            far=ok & (xyz[:, 1] >= 0),
            within2m=ok & (closest <= 2),
            beyond2m=ok & known & (closest > 2),
            no_player=ok & ~known,
            outside=~ok,
        )
        if ai2d:
            kind = kinds[example_key(row)]
            if not np.array_equal(kind != 0, points[:, 3].astype(bool)):
                raise ValueError("AI ball category mismatch")
            for index, label in enumerate(info["labels"]):
                groups[label] = ok & (kind == index)
        for key, mask in groups.items():
            pools[row["split"], key].append(np.stack((points[mask, 3], err[mask])))
    result: Row = {
        "train": {},
        "val": {},
        "ball_sha256": AI_SHA if ai2d else MANIFEST_SHA,
        "teacher_sha256": TEACHER,
    }
    for (split, key), arrays in pools.items():
        detected, error = np.concatenate(arrays, axis=1)
        result[split][key] = summarize(
            detected.astype(bool), None if key == "outside" else error
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--ball-dir", type=Path)
    parser.add_argument("--ai2d", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            audit(VideoInputs(args.data), args.ball_dir, ai2d=args.ai2d),
            indent=2,
            allow_nan=False,
        )
    )
