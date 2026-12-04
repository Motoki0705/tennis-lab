"""Pre-render QA-passing W1 grid candidates and assemble a later CPU selection."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from adapter import (
    MANIFEST_SHA,
    compose_jpeg,
    read_proxy_depth,
    read_shared_proxy,
    render_layers,
    scene_geometry,
    vendor_view,
    verified_weatheredit_build,
)
from frozen_views import IMAGE_SIZE, FrozenViews
from geometry_qa import GEOMETRY_RULE
from shards import _validate_outputs, _verify_saved_images
from smoke import GRID, GRID_PROXY_SHA, QA_ANCHORS_SHA, grid_geometry_gate
from train_proxy import TRAIN_DEPTH_SCHEMA, edit_rows

from src.synthetic_data_generation.dataset.court.scale.publication import (
    contained,
    read_json,
)
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

RECIPES = {
    label: recipe for recipes in GRID.values() for label, recipe in recipes.items()
}
STAGE_SCHEMA = "court_weather_sun_w1_candidate_cache_v1"
RECEIPT_SCHEMA = "court_weather_sun_w1_candidate_shard_v1"
MEASUREMENTS = (
    "gpu_used_mib",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "host_peak_rss_bytes",
    "gaussians",
)
SHARD_SIZE = 64


def checked_gates(
    calibration: dict[str, Any], keys: set[str], build_sha: str
) -> dict[str, dict[str, Any]]:
    if (
        calibration.get("schema") != "court_weather_sun_w1_grid_qa_v1"
        or calibration["view_manifest_sha256"] != MANIFEST_SHA
        or calibration["proxy_manifest_sha256"] != GRID_PROXY_SHA
        or calibration["qa_anchors_sha256"] != QA_ANCHORS_SHA
        or calibration["geometry_rule"] != GEOMETRY_RULE
        or calibration["build_sha256"] != build_sha
        or calibration["candidate_settings"] != GRID
        or calibration["gates"].keys() != RECIPES.keys()
        or len(calibration["views"]) != len(keys) * len(RECIPES)
    ):
        raise ValueError("Unpinned or incomplete W1 calibration evidence.")
    gates: dict[str, dict[str, Any]] = calibration["gates"]
    for name, gate in gates.items():
        rows = [row for row in calibration["views"] if row["candidate"] == name]
        if {
            row["base_sample_id"] for row in rows
        } != keys or gate != grid_geometry_gate(rows):
            raise ValueError(f"Calibration inventory or QA result changed for {name}.")
    return gates


def stage_rows(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    effect = name.split("-")[0]
    return [row for row in rows if row["edit"]["weather"]["kind"] == effect]


def _verify_stage_output(path: Path, plan: dict[str, Any]) -> None:
    if read_json(path)["plan"] != plan:
        raise ValueError(f"Candidate cache plan changed: {path}")


def _samples(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "base_sample_id": row["base_sample_id"],
            "a0_jpeg_sha256": row["a0_jpeg"]["sha256"],
        }
        for row in rows
    ]


def _render_batch(
    dest: Path,
    plan: dict[str, Any],
    rows: list[dict[str, Any]],
    views: FrozenViews,
    scene: dict[str, Any],
    depth_manifest_path: Path,
    depths: dict[str, Any],
    vendor: Path,
) -> dict[str, Any]:
    samples = _samples(rows)
    ids = [sample["base_sample_id"] for sample in samples]
    if dest.exists():
        receipt: dict[str, Any] = read_json(dest / "receipt.json")
        if (
            receipt["schema"] != RECEIPT_SCHEMA
            or receipt["plan"] != plan
            or receipt["ids"] != ids
            or receipt["jpeg_sha256"].keys() != set(ids)
        ):
            raise ValueError(f"Candidate batch receipt changed: {dest}")
        _verify_saved_images(dest / "images", receipt["jpeg_sha256"])
        return receipt
    started = monotonic()
    requests = []
    for row, key in zip(rows, ids, strict=True):
        z_path, _ = read_proxy_depth(depth_manifest_path, depths, key, IMAGE_SIZE)
        requests.append(
            {
                **vendor_view(row, scene, z_path),
                "weather": row["edit"]["weather"],
                "recipe": plan["recipe"],
            }
        )
    with TemporaryDirectory(dir=dest.parent, prefix=".w1-grid-shard-") as raw:
        temp = Path(raw)
        work, bundle = temp / "render", temp / "bundle"
        images = bundle / "images"
        images.mkdir(parents=True)
        errors: dict[str, str] = {}
        try:
            stats = render_layers(vendor, work, scene["vendor_scene"], requests)
            for row, frame in zip(rows, stats["views"], strict=True):
                key = row["base_sample_id"]
                try:
                    jpeg, _ = views.a0(row)
                    compose_jpeg(
                        jpeg, work / "layers" / frame["file"], images / (key + ".jpg")
                    )
                except (OSError, ValueError) as exc:
                    errors[key] = str(exc)
            hashes = _validate_outputs(images, samples, errors)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            save_json_atomic(
                {
                    "job_id": os.environ["TENNIS_RUN_ID"],
                    "error": str(exc),
                    "failed": errors or dict.fromkeys(ids, str(exc)),
                },
                dest.parent / (dest.name + ".failure.json"),
            )
            raise
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "plan": plan,
            "ids": ids,
            "job_id": os.environ["TENNIS_RUN_ID"],
            "jpeg_sha256": hashes,
            "wall_seconds": monotonic() - started,
            "raster_cuda_seconds": sum(row["raster_cuda_ms"] for row in stats["views"])
            / 1_000,
            "jpeg_bytes": sum(p.stat().st_size for p in images.iterdir()),
            "peaks": {k: max(row[k] for row in stats["views"]) for k in MEASUREMENTS},
        }
        save_json_atomic(receipt, bundle / "receipt.json")
        bundle.rename(dest)
    return receipt


def cached_manifest(
    cache: Path, name: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    root = cache / name
    manifest: dict[str, Any] = read_json(root / "manifest.json")
    images = manifest["images"]
    if (
        manifest.get("schema") != STAGE_SCHEMA
        or manifest["plan"]["name"] != name
        or manifest["plan"]["recipe"] != RECIPES[name]
        or manifest["plan"]["view_manifest_sha256"] != MANIFEST_SHA
        or set(images) != {row["base_sample_id"] for row in stage_rows(rows, name)}
    ):
        raise ValueError(f"Incomplete or mismatched candidate cache: {name}")
    return manifest


def cache_stage(
    cache: Path,
    plan: dict[str, Any],
    rows: list[dict[str, Any]],
    views: FrozenViews,
    scene: dict[str, Any],
    depth_manifest_path: Path,
    depths: dict[str, Any],
    vendor: Path,
) -> Path:
    root = cache / str(plan["name"])
    shards = root / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    out = root / "manifest.json"
    with (root / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            _verify_stage_output(out, plan)
        plan_path = root / "plan.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError(f"Candidate cache input changed: {root}")
        save_json_atomic(plan, plan_path)
        receipts = []
        images = {}
        for start in range(0, len(rows), SHARD_SIZE):
            shard = shards / f"{start // SHARD_SIZE:03d}"
            receipt = _render_batch(
                shard,
                plan,
                rows[start : start + SHARD_SIZE],
                views,
                scene,
                depth_manifest_path,
                depths,
                vendor,
            )
            receipts.append(receipt)
            images.update(
                {
                    key: {
                        "path": f"{shard.relative_to(root)}/images/{key}.jpg",
                        "sha256": digest,
                    }
                    for key, digest in receipt["jpeg_sha256"].items()
                }
            )
            print(f"{root.name}: {len(images)}/{len(rows)} cached", flush=True)
        manifest = {
            "schema": STAGE_SCHEMA,
            "plan": plan,
            "images": images,
            "wall_seconds": sum(r["wall_seconds"] for r in receipts),
            "raster_cuda_seconds": sum(r["raster_cuda_seconds"] for r in receipts),
            "jpeg_bytes": sum(r["jpeg_bytes"] for r in receipts),
            "job_ids": sorted({r["job_id"] for r in receipts}),
            "peaks": {
                key: max(r["peaks"][key] for r in receipts) for key in MEASUREMENTS
            },
        }
        if out.exists() and read_json(out) != manifest:
            raise ValueError(f"Candidate cache manifest changed: {out}")
        if not out.exists():
            save_json_atomic(manifest, out)
    return out


def render_context(args: argparse.Namespace) -> tuple[Any, ...]:
    views = FrozenViews.read(args.inputs, MANIFEST_SHA)
    rows = edit_rows(views)
    scene = scene_geometry(views, args.scene_root)
    proxy = read_shared_proxy(args.calibration_proxy, views, scene)
    build = verified_weatheredit_build(args.vendor_root)
    depths = read_json(args.train_depths)
    if (
        file_sha256(args.calibration_proxy) != GRID_PROXY_SHA
        or file_sha256(args.train_depths) != args.depth_manifest_sha256
        or depths.get("schema") != TRAIN_DEPTH_SCHEMA
        or depths["calibration_proxy_sha256"] != GRID_PROXY_SHA
        or depths["geometry_sha256"] != proxy["mesh_sha256"]
        or depths["view_manifest_sha256"] != views.sha
        or (depths["near_z"], depths["far_z"]) != (scene["near_z"], scene["far_z"])
        or depths["views"].keys() != {row["base_sample_id"] for row in rows}
    ):
        raise ValueError(
            "Training depths do not match the frozen W1/W2 geometry and IDs."
        )
    return views, rows, scene, build, depths


def run(args: argparse.Namespace) -> None:
    views, rows, scene, build, depths = render_context(args)
    calibration_keys = {row["base_sample_id"] for row in views.calibration()}
    qa_path = args.calibration_output / "b00/calibration.json"
    calibration_job = read_json(args.calibration_output / "smoke.json")
    if (
        calibration_job["run_kind"] != "shared_grid"
        or calibration_job["job_id"] != args.calibration_job.removesuffix(".job")
        or calibration_job["build"]["build_sha256"] != build["build_sha256"]
    ):
        raise ValueError(
            "Expected the completed calibration queue job and its pinned build."
        )
    gates = checked_gates(read_json(qa_path), calibration_keys, build["build_sha256"])
    qa_sha = file_sha256(qa_path)
    job = os.environ["TENNIS_RUN_ID"]
    result = {"job_id": job, "calibration_sha256": qa_sha, "stages": {}}
    args.cache.mkdir(parents=True, exist_ok=True)
    for name in args.stages:
        if not gates[name]["passed"]:
            result["stages"][name] = {"status": "rejected_by_qa", **gates[name]}
            print(f"{name}: QA rejected; no images rendered", flush=True)
            continue
        plan = {
            "name": name,
            "recipe": RECIPES[name],
            "view_manifest_sha256": views.sha,
            "calibration_sha256": qa_sha,
            "train_depth_sha256": args.depth_manifest_sha256,
            "generator_commit": build["weatheredit_commit"],
            "build_sha256": build["build_sha256"],
            "geometry_rule": GEOMETRY_RULE,
        }
        path = cache_stage(
            args.cache,
            plan,
            stage_rows(rows, name),
            views,
            scene,
            args.train_depths,
            depths,
            args.vendor_root,
        )
        result["stages"][name] = {"status": "cached", "sha256": file_sha256(path)}
    save_json_atomic(result, args.cache / (job + ".json"))


def selected_labels(selection: dict[str, Any]) -> dict[tuple[str, str], str]:
    if set(selection) != GRID.keys() or any(
        set(selection[effect]) != {"weak", "medium"} for effect in GRID
    ):
        raise ValueError("Select weak and medium explicitly for both rain and fog.")
    labels = {
        (effect, level): name
        for effect in GRID
        for level, name in selection[effect].items()
    }
    if any(name not in GRID[effect] for (effect, _), name in labels.items()):
        raise ValueError("A candidate must belong to the selected effect.")
    return labels


def assemble(args: argparse.Namespace) -> None:
    views = FrozenViews.read(args.inputs, MANIFEST_SHA)
    rows = edit_rows(views)
    labels = selected_labels(read_json(args.selection))
    manifests = {
        name: cached_manifest(args.cache, name, rows) for name in set(labels.values())
    }
    pins = (
        "generator_commit",
        "build_sha256",
        "calibration_sha256",
        "train_depth_sha256",
    )
    values = {k: {m["plan"][k] for m in manifests.values()} for k in pins}
    if any(len(value) != 1 for value in values.values()):
        raise ValueError(
            "Selected candidates must share all build, calibration and depth pins."
        )
    shared = {k: next(iter(value)) for k, value in values.items()}
    counts: Counter[str] = Counter()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(views.root):
        raise ValueError("Use a new W1 publication directory outside frozen inputs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".weather-publish-") as raw:
        bundle = Path(raw) / "publication"
        images = bundle / "edited-jpegs"
        images.mkdir(parents=True)
        for row in rows:
            key, weather = row["base_sample_id"], row["edit"]["weather"]
            name = labels[(weather["kind"], weather["strength"])]
            pin = manifests[name]["images"][key]
            path = contained(args.cache / name, pin["path"])
            if file_sha256(path) != pin["sha256"]:
                raise ValueError(f"Selected cached JPEG changed: {key}")
            shutil.copyfile(path, images / (key + ".jpg"))
            counts[name] += 1
        _validate_outputs(images, _samples(rows), {})
        save_json_atomic(
            {
                "generator_commit": shared["generator_commit"],
                "dependencies": {"weatheredit_build_sha256": shared["build_sha256"]},
                "weights": {},
                "settings": {
                    "condition": "W1",
                    "strength_status": "frozen",
                    "view_manifest_sha256": views.sha,
                    "calibration_sha256": shared["calibration_sha256"],
                    "train_depth_sha256": shared["train_depth_sha256"],
                    "selection": read_json(args.selection),
                    "candidate_manifests": {
                        name: {
                            "sha256": file_sha256(args.cache / name / "manifest.json"),
                            "recipe": RECIPES[name],
                            "used_images": counts[name],
                        }
                        for name in sorted(manifests)
                    },
                },
                "failed_sample_ids": [],
            },
            bundle / "provenance.json",
        )
        bundle.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("check", "render", "assemble"):
        sub = modes.add_parser(mode)
        sub.add_argument("--inputs", type=Path, required=True)
        if mode != "assemble":
            for arg in (
                "scene-root",
                "vendor-root",
                "calibration-proxy",
                "train-depths",
            ):
                sub.add_argument(f"--{arg}", type=Path, required=True)
            sub.add_argument("--depth-manifest-sha256", required=True)
        if mode != "check":
            sub.add_argument("--cache", type=Path, required=True)
        if mode == "render":
            sub.add_argument("--calibration-output", type=Path, required=True)
            sub.add_argument("--calibration-job", required=True)
            sub.add_argument(
                "--stages", choices=tuple(RECIPES), nargs="+", required=True
            )
        if mode == "assemble":
            sub.add_argument("--selection", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "check":
        render_context(args)
        print(
            "Frozen edited IDs, WeatherEdit build and shared training depths verified."
        )
    elif args.mode == "render":
        if not os.getenv("TENNIS_RUN_ID") or len(args.stages) != len(set(args.stages)):
            parser.error("Render through training queue with distinct candidates.")
        run(args)
    else:
        assemble(args)


if __name__ == "__main__":
    main()
