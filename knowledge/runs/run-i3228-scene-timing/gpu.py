"""Estimate GPU work from verified outputs and historical GPU timing records."""

from __future__ import annotations

import argparse
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from run import BUNDLE, CONDITION, I2363_BUNDLE, cpu_only, head, read_json, snapshot

from src.tennis_scene.pipeline.storage.codec import verified_array_path
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

KERNELS = {
    "dino": ("dino_4scale_swin_l", 1, "DINO"),
    "vitpose": ("vitpose_h", 8, "ViTPose"),
    "hmr2": ("hmr2", 16, "HMR2"),
    "clip": ("clipreid", 16, "CLIP-ReID"),
}
BANDWIDTH_GBPS = (8, 24)
GVHMR_RECORD = "run-i2355-gvhmr-pred-cam-clamp/records/campaign-additive-finite-1.json"


def arithmetic(path: Path) -> dict[str, Any]:
    """Read existing Nsight SQLite files without creating WAL/SHM files."""
    with sqlite3.connect(
        f"{path.resolve(strict=True).as_uri()}?mode=ro&immutable=1", uri=True
    ) as db:
        count, duration = db.execute(
            'SELECT COUNT(*), SUM("end" - start) FROM CUPTI_ACTIVITY_KIND_KERNEL'
        ).fetchone()
    return {"count": count, "kernel_ms": duration / 1e6, "sha256": dual_sha256(path)}


def calibration(gvhmr_measurements: Path) -> dict[str, Any]:
    knowledge = BUNDLE.parent
    vision = read_json(knowledge / "run-i2336-vision-batch-sweep/metrics.json")[
        "models"
    ]
    appearance = read_json(knowledge / "run-i2335-trt-batch-sweep/metrics.json")[
        "clipreid"
    ]
    body = read_json(knowledge / GVHMR_RECORD)["measurements"]
    types: dict[str, Any] = {}
    for key, (name, batch, _) in KERNELS.items():
        if key == "clip":
            model = appearance[f"c2-b{batch}"]
            measurement = model["measurement"]
        else:
            model = vision[name]["conditions"]["2"]["batches"][str(batch)]
            measurement = model["timing"]
        types[key] = {
            "batch": batch,
            "kernel_ms": model["nsys"]["sum_kernel_duration_ns"] / 1e6,
            "median_ms": measurement["median_ms"],
            "p95_ms": measurement["p95_ms"],
        }

    def source(case: str) -> dict[str, Any]:
        captured = arithmetic(gvhmr_measurements / case / "nsys.sqlite")
        if captured["count"] != body[case]["nsys_gpu_kernels"]:
            raise ValueError(f"Historical trace kernel count differs: {case}")
        return {
            **captured,
            "case": case,
            "median_ms": body[case]["median_ms"],
            "p95_ms": body[case]["p95_ms"],
        }

    types["gvhmr"] = {
        str(length): {
            str(batch): source(f"c2-b{batch}-l{length}") for batch in (1, 2, 4)
        }
        for length in (145, 177)
    }
    return types


def rows(store: StoreReader, node: str, field: str) -> int:
    descriptor = store.descriptor(node)
    return int(descriptor["arrays"][descriptor["payload"][field]["array"]]["shape"][0])


def count_valid_appearance(store: StoreReader, camera: str) -> int:
    node = f"person_appearance_features/{camera}"
    descriptor = store.descriptor(node)
    location = (store.root / store.references[node]["path"]).parent
    name = descriptor["payload"]["appearance_valid"]["array"]
    array = np.load(
        verified_array_path(location, name, descriptor["arrays"]), allow_pickle=False
    )
    return int(np.count_nonzero(array))


def body_lengths(store: StoreReader, node: str) -> list[int]:
    descriptor = store.descriptor(node)
    return [
        descriptor["arrays"][segment["source_frames"]["array"]]["shape"][0]
        for body in descriptor["payload"]["bodies"]
        for segment in body["segments"]
    ]


def transfer_bytes(
    model: str, count: int, *, detection_rows: int = 0
) -> tuple[int, int]:
    # Host copies are from the production pipeline, including FP32 inputs to
    # CUDA that are cast only after the H2D copy.
    spatial = {
        "dino": (750, 1333),
        "vitpose": (256, 192),
        "clip": (256, 128),
        "hmr2": (256, 256),
    }
    values = {"vitpose": 17 * 64 * 48, "clip": 1280, "hmr2": 1024}
    height, width = spatial[model]
    return (
        count * 3 * height * width * 4,
        5 * detection_rows * 4 if model == "dino" else count * values[model] * 4,
    )


def cost(
    model: str, count: int, calibration_data: dict[str, Any], *, detection_rows: int = 0
) -> dict[str, Any]:
    sample = calibration_data[model]
    first, second = transfer_bytes(model, count, detection_rows=detection_rows)
    fractional = count / sample["batch"]
    return {
        "items": count,
        "equivalent_full_batches": fractional,
        "h2d_bytes": first,
        "d2h_bytes": second,
        "kernel_seconds": fractional * sample["kernel_ms"] / 1e3,
        "synchronized_median_seconds": fractional * sample["median_ms"] / 1e3,
        "synchronized_p95_batch_bound_seconds": math.ceil(fractional)
        * sample["p95_ms"]
        / 1e3,
        "transfer_seconds_sensitivity": [
            (first + second) / (bw * 1e9) for bw in reversed(BANDWIDTH_GBPS)
        ],
    }


def gvhmr_cost(lengths: list[int], data: dict[str, Any]) -> dict[str, Any]:
    total_seconds = {
        "kernel_seconds": 0.0,
        "synchronized_median_seconds": 0.0,
        "kernel_linear_or_quadratic_low_seconds": 0.0,
        "synchronized_high_seconds": 0.0,
    }
    batches: dict[str, int] = Counter()
    for length, count in sorted(Counter(lengths).items()):
        for offset in range(0, count, 4):
            batch = min(count - offset, 4)
            batches[f"b{batch}-l{length}"] += 1
            anchor = min((145, 177), key=lambda value: abs(length - value))
            scale = length / anchor
            rates = data[str(anchor)]
            rate = (
                {
                    key: (rates["2"][key] + rates["4"][key]) / 2
                    for key in ("kernel_ms", "median_ms", "p95_ms")
                }
                if batch == 3
                else rates[str(batch)]
            )
            total_seconds["kernel_seconds"] += rate["kernel_ms"] * scale / 1e3
            total_seconds["synchronized_median_seconds"] += (
                rate["median_ms"] * scale / 1e3
            )
            total_seconds["kernel_linear_or_quadratic_low_seconds"] += (
                rate["kernel_ms"] * min(scale, scale**2) / 1e3
            )
            total_seconds["synchronized_high_seconds"] += (
                rate["p95_ms"] * max(scale, scale**2) / 1e3
            )
    frames = sum(lengths)
    h2d = frames * (17 * 3 + 3 + 9 + 6 + 1024) * 4 + len(lengths) * 8
    d2h = frames * (63 + 3 + 10 + 3) * 2 * 4
    return {
        **total_seconds,
        "lengths": lengths,
        "batches": dict(batches),
        "h2d_bytes": h2d,
        "d2h_bytes": d2h,
        "transfer_seconds_sensitivity": [
            (h2d + d2h) / (bw * 1e9) for bw in reversed(BANDWIDTH_GBPS)
        ],
    }


def estimate(i2363: Path, v6: Path, rates: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for clip, frames in CONDITION["clips"].items():
        old, _ = snapshot(i2363, clip)
        body = StoreReader(v6 / "bodies" / clip / "scene.json")
        pose = sum(
            rows(old, f"person_pose_features/{cam}", "source_rows")
            for cam in old.camera_ids
        )
        detection = sum(
            rows(old, f"person_detection/{cam}", "confidence") for cam in old.camera_ids
        )
        appearance = sum(count_valid_appearance(old, cam) for cam in old.camera_ids)
        association = old.descriptor("player_association")["payload"]["diagnostics"][
            "appearance"
        ]
        association_crops = association["recomputed_samples"]
        old_lengths = body_lengths(old, "gvhmr")
        tracked_lengths = body_lengths(body, "gvhmr")
        result[clip] = {
            "frames": frames,
            "camera_count": len(old.camera_ids),
            "dino": cost(
                "dino", frames * len(old.camera_ids), rates, detection_rows=detection
            ),
            "vitpose": {**cost("vitpose", pose, rates), "items_after_flip": 2 * pose},
            "clip_observation": cost("clip", appearance, rates),
            "clip_association": cost("clip", association_crops, rates),
            "hmr2": cost("hmr2", sum(body_lengths(old, "hmr2_features")), rates),
            "gvhmr": gvhmr_cost(old_lengths, rates["gvhmr"]),
            "multiview_hmr2": cost(
                "hmr2", sum(body_lengths(body, "hmr2_features")), rates
            ),
            "multiview_gvhmr": gvhmr_cost(tracked_lengths, rates["gvhmr"]),
        }
    return result


def compare_qualification(i2363: Path, rates: dict[str, Any]) -> dict[str, Any]:
    qualification = i2363 / "i2363-qualification-v2/sync"
    (saved,) = (qualification / "progress").glob("*/recording.json")
    document = read_json(saved)
    if document["status"] != "complete":
        raise ValueError("The synchronized qualification recording is incomplete")
    qualification_store = StoreReader(
        qualification / "annotations/tennis_scene/scene.json"
    )
    detection_rows = sum(
        rows(qualification_store, f"person_detection/{cam}", "confidence")
        for cam in qualification_store.camera_ids
    )
    names = {properties[2]: key for key, properties in KERNELS.items()}
    names.update({"GVHMR": "gvhmr", "GVHMR-network": "gvhmr"})
    models = defaultdict(
        lambda: {
            "observed_inference_wall_s": 0.0,
            "observed_transfer_wall_s": 0.0,
            "items": 0,
            "batches": [],
            "transfer_operations": {},
        }
    )
    gvhmr_lengths = []
    for event in document["events"]:
        attrs = event["attributes"]
        key = names.get(attrs.get("model"))
        stage = event["stage"]
        if key is None or stage not in {"inference", "transfer"}:
            continue
        elapsed = (event["end_ns"] - event["start_ns"]) / 1e9
        row = models[key]
        row[f"observed_{stage}_wall_s"] += elapsed
        if stage == "inference":
            count = attrs.get("batch_items", attrs["batch_shape"][0])
            row["items"] += count
            row["batches"].append(tuple(attrs["batch_shape"]))
            if key == "gvhmr":
                gvhmr_lengths.extend([attrs["batch_shape"][1]] * count)
        else:
            operations = row["transfer_operations"]
            operation = attrs["operation"]
            operations[operation] = operations.get(operation, 0.0) + elapsed
    for key, row in models.items():
        if not row["batches"]:
            raise ValueError(f"Qualification has no forward for {key}")
        row["batches"] = {
            "x".join(map(str, shape)): count
            for shape, count in sorted(Counter(row["batches"]).items())
        }
        model = (
            gvhmr_cost(gvhmr_lengths, rates["gvhmr"])
            if key == "gvhmr"
            else cost(key, row["items"], rates, detection_rows=detection_rows)
        )
        row["estimate_on_qualification_workload"] = model
        row["median_vs_observed_inference_relative_error"] = (
            model["synchronized_median_seconds"] / row["observed_inference_wall_s"] - 1
        )
        row["copy_sensitivity_vs_transfer_span_relative_error"] = [
            value / row["observed_transfer_wall_s"] - 1
            for value in model["transfer_seconds_sensitivity"]
        ]
    return {
        "recording_sha256": dual_sha256(saved),
        "models": dict(models),
        "published_summary": read_json(I2363_BUNDLE / "qualification-v2.json")[
            "passes"
        ]["sync"]["recorded_wall_seconds"],
    }


def add_recorded_span_sensitivity(
    clips: dict[str, Any], qualification: dict[str, Any]
) -> None:
    models_by_stage = {
        **{name: name for name in ("dino", "vitpose", "hmr2", "gvhmr")},
        "clip_observation": "clip",
        "clip_association": "clip",
        "multiview_hmr2": "hmr2",
        "multiview_gvhmr": "gvhmr",
    }
    for stage, model in models_by_stage.items():
        reference = qualification["models"][model]
        observed = (
            reference["observed_inference_wall_s"]
            + reference["observed_transfer_wall_s"]
        )
        ratio = (
            observed
            / reference["estimate_on_qualification_workload"][
                "synchronized_median_seconds"
            ]
        )
        for clip in clips.values():
            clip[stage]["recorded_span_seconds_sensitivity"] = (
                clip[stage]["synchronized_median_seconds"] * ratio
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("i2363", "v6-work", "gvhmr-measurements", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with cpu_only():
        revision = head()
        root = args.i2363.resolve(strict=True)
        v6 = args.v6_work.resolve(strict=True)
        output = args.output.resolve()
        if (
            not output.is_relative_to(Path("outputs").resolve())
            or output.is_relative_to(root)
            or output.is_relative_to(v6)
        ):
            parser.error("Write GPU estimates to a dedicated worktree output")
        rates = calibration(args.gvhmr_measurements)
        clips = estimate(root, v6, rates)
        qualification = compare_qualification(root, rates)
        add_recorded_span_sensitivity(clips, qualification)
        receipt = {
            "main_commit": CONDITION["main_commit"],
            "checkout_head": revision,
            "cuda_visible_devices": "",
            "cuda_initialized": False,
            "historical_rates": rates,
            "transfer_bandwidth_sensitivity_GBps": BANDWIDTH_GBPS,
            "clips": clips,
            "qualification": qualification,
        }
        write_json_atomic(output, receipt)


if __name__ == "__main__":
    main()
