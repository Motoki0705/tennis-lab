"""Export paired Court V3 views. Only the explicit train split exports supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.utils.schema.court import STANDARD_COURT_CONFIG, court_keypoints_3d

Array: TypeAlias = NDArray[np.float64]
Record = dict[str, Any]
SIZE = (1024, 576)
TRAIN_PAIRS = {"B00": [(51, 52), (10, 12)], "B01": [(84, 86), (135, 140)]}


def pixel_intrinsics(
    intrinsics: list[float], source: tuple[int, int], size: tuple[int, int]
) -> Array:
    """Change zero-centred source indices to corner coordinates before resizing."""
    k = np.array(intrinsics, dtype=np.float64).reshape(3, 3)
    if (
        not np.isfinite(k).all()
        or not np.array_equal(k[2], [0, 0, 1])
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("Invalid pixel intrinsics")
    k[:2, 2] += 0.5
    k[:2] *= (np.array(size) / source)[:, None]
    return k


def rigid(matrix: Array) -> None:
    r = matrix[:3, :3]
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        or np.linalg.det(r) < 0
    ):
        raise ValueError("Expected rigid right-handed transform")


def project(world: Array, camera: Array, k: Array) -> tuple[Array, Array]:
    """Project from metres to pixel indices and return signed OpenCV depths."""
    rigid(camera)
    local = (world - camera[:3, 3]) @ camera[:3, :3]
    if np.any(np.abs(local[:, 2]) < 1e-8):
        raise ValueError("Projection at zero depth")
    uv = (local @ k.T)[:, :2] / local[:, 2:] - 0.5
    return uv, local[:, 2]


def check_pair(a: Record, b: Record, *, training: bool = False) -> None:
    required = "train" if training else "validation"
    if a["split"] != required or b["split"] != required:
        raise ValueError(f"Only {required} pairs are allowed")
    if a["sample_id"] == b["sample_id"]:
        raise ValueError("Require distinct views")
    left, right = (s["target_court"]["binding"] for s in (a, b))
    if any(
        left[key] != right[key] for key in ("court_instance_id", "scene_from_court")
    ):
        raise ValueError("Different target court")


def view(record: Record) -> tuple[Record, Record]:
    """Independently reproject physical KP14 and check packed evidence by ID."""
    camera = record["camera"]
    if camera["camera_id"] != record["sample_id"]:
        raise ValueError("Camera/sample mismatch")
    src = (record["width"], record["height"])
    if src != (camera["width"], camera["height"]):
        raise ValueError("Image/camera size mismatch")
    c2w = np.array(camera["camera_to_scene"], dtype=float).reshape(4, 4)
    k = pixel_intrinsics(camera["intrinsics"], src, SIZE)
    binding = record["target_court"]["binding"]
    frame = np.array(binding["scene_from_court"], dtype=float).reshape(4, 4)
    rigid(frame)
    court = court_keypoints_3d(STANDARD_COURT_CONFIG)[:14].numpy().astype(np.float64)
    world = court @ frame[:3, :3].T + frame[:3, 3]
    uv, z = project(world, c2w, k)
    target = binding["court_instance_id"]
    (labels,) = [
        c for c in record["projection"]["courts"] if c["court_instance_id"] == target
    ]
    points = []
    for group in labels["classes"]:
        (point,) = group["points"]
        points.append(point)
    points.sort(key=lambda p: p["physical_index"])
    if [p["physical_index"] for p in points] != list(range(14)):
        raise ValueError("Expected one physical KP14 inventory")
    visible = np.array([p["renderer_visible"] for p in points], dtype=bool)
    if visible.sum() < 9 or any(
        p["renderer_visible"] and not (p["in_frame"] and p["in_front"]) for p in points
    ):
        raise ValueError("Invalid target visibility")
    if np.any(z[visible] <= 0):
        raise ValueError("Visible point behind camera")
    stored = np.array([p["uv"] for p in points if p["renderer_visible"]])
    delta = np.linalg.norm(
        (stored + 0.5) * np.array(SIZE) / src - 0.5 - uv[visible], axis=1
    )
    if not np.isfinite(delta).all() or delta.max() > 0.001:
        raise ValueError("Target projection disagrees with the published camera")
    return {"K": k.tolist(), "c2w": c2w.tolist()}, {
        "id": record["sample_id"],
        "court": target,
        "kp": uv.tolist(),
        "depth_m": z.tolist(),
        "visible": visible.tolist(),
        "max_check_px": float(delta.max()),
    }


def prepare(
    root: Path, output: Path, *, mode: Literal["probe", "fit"] | None = None
) -> None:
    plan = json.loads(Path(__file__).with_name("pairs.json").read_text())
    training = mode is not None
    if training:
        selected = (
            json.loads(Path(__file__).with_name("train_pairs.json").read_text())
            if mode == "fit"
            else TRAIN_PAIRS
        )
        if set(selected) != {"B00", "B01"}:
            raise ValueError("Only exploration venues may be used for training")
        plan = {
            name: ("train", plan[name][1], pairs) for name, pairs in selected.items()
        }
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, (split, checksum, pairs) in plan.items():
        store = open_court_store(root / name / "datasets/court")
        if (
            store.metadata["schema"] != "canonical_court_dataset_v3"
            or store.metadata["scene_id"] != name
            or store.descriptor["index_sha256"] != checksum
        ):
            raise ValueError(f"Unpinned dataset {name}")
        if training:
            count = 64 if mode == "fit" else 2
            if (
                len(pairs) != count
                or len({index for pair in pairs for index in pair}) != 2 * count
            ):
                raise ValueError("Unexpected number or duplicate training images")
        for i, (a, b) in enumerate(pairs):
            first, second = store.record(a), store.record(b)
            check_pair(first, second, training=training)
            source, ref = view(first)
            target, gt = view(second)
            translation = float(
                np.linalg.norm(
                    np.array(source["c2w"])[:3, 3] - np.array(target["c2w"])[:3, 3]
                )
            )
            if translation < 0.8:
                raise ValueError("Expected camera displacement of at least 0.8 m")
            key = f"{name}-{'train-' if training else ''}{i}"
            if mode == "fit":
                key = f"{name}-train-{i:02d}"
            inputs = output / "inputs" / key
            inputs.mkdir(parents=True)
            truth = output / ("supervision" if training else "truth") / key
            truth.mkdir(parents=True)
            for index, record, path in (
                (a, first, inputs / "reference.png"),
                (b, second, truth / "target.png"),
            ):
                img = Image.fromarray(store.rgb(index))
                if img.size != (record["width"], record["height"]):
                    raise ValueError("JPEG size mismatch")
                img.resize(SIZE, Image.Resampling.LANCZOS).save(path)
            # Known context geometry only. Never use target depth to estimate scene scale.
            near = float(np.median(np.array(ref["depth_m"])[ref["visible"]]))
            spec = {
                "convention": "opencv",
                "contexts": [{"image": "reference.png", **source, "near_depth": near}],
                "targets": [{**target, "size": SIZE}],
            }
            (inputs / "scene.json").write_text(json.dumps(spec, indent=2))
            rows.append(
                {
                    "case": key,
                    "split": split,
                    "translation_m": translation,
                    "reference": ref,
                    "target": gt,
                    "input_sha256": {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(inputs.iterdir())
                    },
                }
            )
            if mode == "fit":
                rows[-1]["target_sha256"] = hashlib.sha256(
                    (truth / "target.png").read_bytes()
                ).hexdigest()
                rows[-1]["groups"] = [r["trajectory_group_id"] for r in (first, second)]
    (output / ("supervision" if training else "truth") / "manifest.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("data/synthetic_data_generation/scenes")
    )
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-probe", action="store_const", const="probe", dest="mode")
    mode.add_argument("--train", action="store_const", const="fit", dest="mode")
    args = parser.parse_args()
    prepare(args.root, args.output, mode=args.mode)
