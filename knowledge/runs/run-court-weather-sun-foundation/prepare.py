"""Freeze the cached B00 cameras and publish the original RGB as A0."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
from publish import verify_identity

from src.synthetic_data_generation.alignment.contracts import AlignmentResult
from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.synthetic_data_generation.dataset.court.scale.core import (
    canonical_bytes,
    digest,
)
from src.synthetic_data_generation.dataset.court.scale.publication import (
    contained,
    execute_request,
    freeze_request,
    read_json,
)
from src.synthetic_data_generation.dataset.court.scale.recipes import QualityPolicy
from src.synthetic_data_generation.reconstruction.scene_export import (
    validate_standard_scene_export,
)
from src.synthetic_data_generation.scene_contract import SceneCamera
from src.tasks.court_detection.configuration import (
    SyntheticCourtDatasetSubsetSourceConfig,
    TennisCourtEvaluationSourceConfig,
)
from src.tasks.court_detection.data.inputs.synthetic_court_dataset_subset import (
    SyntheticCourtDatasetSubsetInput,
    read_subset,
)
from src.tasks.court_detection.scaling.real_split import (
    TennisCourtEvaluationInput,
    video_id,
)
from src.tasks.court_detection.target_schemas import (
    LINE_TARGET_SCHEMA,
    SEGMENTATION_TARGET_SCHEMA,
    SEMANTIC_LINE_TARGET_SCHEMA,
)
from src.utils.data.image_record_store import ImageRecordStore, file_sha256

SCENE = "B00"
COURT = "court-000"
SEED = 42
WEATHER = tuple(product(("rain", "fog"), ("weak", "medium")))
AZIMUTH = (0, 90, 180, 270)
ELEVATION = (15, 45, 75)
IRRADIANCE = (0.75, 1.0, 1.25)
TCD_SOURCE = "https://github.com/yastrebksv/TennisCourtDetector/blob/e5cd4f1ce26b15361700d3d89e068cbf0e82749e/README.md"
TCD_SNAPSHOT_DATE = "2024-03-15"


@dataclass(frozen=True)
class View:
    store: ImageRecordStore
    path: str
    row: int
    record: dict[str, Any]

    @property
    def id(self) -> str:
        return self.record["sample_id"]

    @property
    def trajectory(self) -> str:
        return self.record["trajectory_id"]


def write_json(path: Path, data: object) -> str:
    body = canonical_bytes(data)
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def reject_render(*_args: object) -> Any:
    raise RuntimeError("B00 cache did not cover its frozen request.")


def publish_reused_pool(source: Path, root: Path) -> tuple[Path, dict[str, Any]]:
    version = read_json(source)
    request_path = contained(source.parent, version["request_path"])
    if file_sha256(request_path) != version["request_sha256"]:
        raise ValueError("Original pool request changed.")
    request = read_json(request_path)
    scene = next(scene for scene in version["scenes"] if scene["scene_id"] == SCENE)
    asset = read_json(contained(source.parent, scene["asset_manifest_path"]))
    plan = read_json(contained(source.parent, scene["plan_path"]))
    for entry in plan["trajectory_group_refs"]:
        curve = contained(source.parent, entry["path"])
        target = root / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(curve, target)
    for entry in scene["render_caches"]:
        cache = contained(source.parent, entry["path"])
        if file_sha256(cache) != entry["sha256"]:
            raise ValueError("Original pool cache completion changed.")
        shutil.copytree(
            cache.parent, (root / entry["path"]).parent, copy_function=os.link
        )
    frozen = freeze_request(
        root,
        plans=[plan],
        assets=[asset],
        quality=QualityPolicy(**request["quality"]),
        renderer=request["renderer"],
    )
    frozen_scene = read_json(frozen)["scenes"][0]
    if any(scene[key] != value for key, value in frozen_scene.items()):
        raise ValueError("B00 request no longer matches the original publication.")
    publication = execute_request(root, frozen, reject_render)
    reused = read_json(publication)["scenes"][0]
    for key in ("stores", "accepted_ids_sha256", "render_caches"):
        if reused[key] != scene[key]:
            raise ValueError(f"B00 cache projection changed original {key}.")
    if (
        reused["counts"]["rendered_unique"]
        or reused["counts"]["render_cache_reused"] != 6935
    ):
        raise ValueError("Expected all 6,935 B00 images to be reused.")
    return publication, request["renderer"]


def select_views(source: Path, publication: Path) -> dict[str, list[View]]:
    scene = read_json(publication)["scenes"][0]
    pool = {}
    for entry in scene["stores"]:
        store = open_court_store(publication.parent / entry["path"])
        for row in range(len(store)):
            record = store.record(row)
            selection = View(store, entry["path"], row, record)
            pool[selection.id] = selection

    def candidates(split: str) -> list[View]:
        manifest = source.parent / f"scene-1.{split}.subset.json"
        selection, linked_source = read_subset(
            manifest, "train" if split == "train" else "val"
        )
        if linked_source != source or any(
            row["scene_id"] != SCENE for row in selection["samples"]
        ):
            raise ValueError(
                "Expected published B00 train/val subsets of the named pool."
            )
        return [
            item
            for row in selection["samples"]
            if (item := pool[row["sample_id"]]).record["target_court"]["binding"][
                "court_instance_id"
            ]
            == COURT
        ]

    train = candidates("train")
    held_out: dict[str, list[View]] = defaultdict(list)
    for view in candidates("val"):
        held_out[view.trajectory].append(view)
    ordered_groups = sorted(
        held_out, key=lambda group: digest([SEED, "held-out", group])
    )
    roles = {"calibration": 32, "stress": 32, "fit_val": 16}
    if len(ordered_groups) != len(roles):
        raise ValueError("Expected three existing B00 holdout trajectories.")
    cohorts = {
        "train": train[:2048],
        **{
            name: held_out[group][:count]
            for (name, count), group in zip(roles.items(), ordered_groups, strict=True)
        },
    }
    for role, rows in cohorts.items():
        if len(rows) != (2048 if role == "train" else roles[role]) or len(
            {v.id for v in rows}
        ) != len(rows):
            raise ValueError(f"Incorrect or duplicate view membership for {role}.")
    for first, second in combinations(cohorts, 2):
        for field in ("trajectory", "id"):
            if {getattr(v, field) for v in cohorts[first]} & {
                getattr(v, field) for v in cohorts[second]
            }:
                raise ValueError(f"{field} overlaps between {first} and {second}.")
    return cohorts


def edited_half(train: Sequence[View]) -> list[View]:
    by_trajectory: dict[str, list[View]] = defaultdict(list)
    for view in train:
        by_trajectory[view.trajectory].append(view)
    odd = sorted(
        [key for key, rows in by_trajectory.items() if len(rows) % 2],
        key=lambda key: digest([SEED, "odd-trajectories", key]),
    )
    round_up = set(odd[: len(odd) // 2])
    selected = set()
    for trajectory, rows in by_trajectory.items():
        selected.update(
            view.id
            for view in sorted(rows, key=lambda v: digest([SEED, "edit", v.id]))[
                : len(rows) // 2 + int(trajectory in round_up)
            ]
        )
    if len(selected) != 1024:
        raise ValueError("Expected half of the training set to be edited.")
    return [view for view in train if view.id in selected]


def solar_cycle() -> list[tuple[int, int, float]]:
    # All 36 cells occur once per cycle. The 16-cell prefix balances the marginals
    # (4 extras per azimuth, 5/5/6 per elevation and irradiance).
    extra = [
        (az, ELEVATION[(i + alt) % 3], IRRADIANCE[(i + power) % 3])
        for alt, power in ((0, 0), (1, 1), (2, 2), (0, 1))
        for i, az in enumerate(AZIMUTH)
    ]
    remaining = sorted(set(product(AZIMUTH, ELEVATION, IRRADIANCE)) - set(extra))
    return extra + remaining


def assignments(role: str, views: Sequence[View]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {view.id: {} for view in views}
    weather_order = sorted(
        views, key=lambda v: (v.trajectory, digest([SEED, role, "weather", v.id]))
    )
    clip_count = len(views) // len(WEATHER)
    # Eight cameras share each simulation frame in the training cohort. Smaller
    # held-out cohorts use two per state and independent clip seeds.
    views_per_state = 8 if role == "train" else 2
    frames_per_clip = math.ceil(clip_count / views_per_state)
    for i, view in enumerate(weather_order):
        clip = i % len(WEATHER)
        kind, strength = WEATHER[clip]
        frame = i // len(WEATHER) // views_per_state
        tick = clip * frames_per_clip + frame
        result[view.id]["weather"] = {
            "kind": kind,
            "strength": strength,
            "clip_id": f"{role}-{kind}-{strength}",
            "frame_index": frame,
            "frame_rate_hz": 24,
            "time_tick": tick,
            "time_seconds": tick / 24,
            "particle_seed": int(digest([SEED, role, kind, strength])[:8], 16),
        }
    sun_order = sorted(
        views, key=lambda v: (v.trajectory, digest([SEED, role, "sun", v.id]))
    )
    cycle = solar_cycle()
    for i, view in enumerate(sun_order):
        az, elevation, power = cycle[i % len(cycle)]
        a, h = math.radians(az), math.radians(elevation)
        result[view.id]["sun"] = {
            "azimuth_deg": az,
            "elevation_deg": elevation,
            "relative_direct_irradiance": power,
            "direction_to_sun_in_court": [
                math.cos(h) * math.cos(a),
                math.cos(h) * math.sin(a),
                math.sin(h),
            ],
        }
    return result


def fingerprint(path: Path, root: Path) -> dict[str, str]:
    return {"path": path.relative_to(root).as_posix(), "sha256": file_sha256(path)}


def scene_evidence(
    scene_root: Path, raw_video: Path, asset: dict[str, Any]
) -> tuple[dict[str, Any], list[Path]]:
    source_scene = Path(asset["source_scene_path"]).parents[2]
    for pin in asset["files"]:
        relative = Path(pin["path"]).relative_to(source_scene)
        if file_sha256(contained(scene_root, relative.as_posix())) != pin["sha256"]:
            raise ValueError(f"Frozen B00 scene asset changed: {relative}")
    reconstruction = scene_root / "reconstruction"
    public = validate_standard_scene_export(reconstruction / "export/scene.json")
    frames = read_json(reconstruction / "frames/frames.json")
    rows = {
        row["source_frame_index"]: row for row in frames["frames"] if row["accepted"]
    }
    if public.scene_id != SCENE or set(rows) != {
        cam.source_frame_index for cam in public.cameras
    }:
        raise ValueError(
            "Public B00 camera export disagrees with accepted source frames."
        )
    inputs = []
    source_images = []
    for camera in public.cameras:
        source = rows[camera.source_frame_index]
        accepted = contained(reconstruction / "frames/raw", source["filename"])
        source_images.append(accepted)
        inputs.append(
            {
                "camera_id": camera.camera_id,
                "source_frame_index": camera.source_frame_index,
                "time_seconds": source["source_time_seconds"],
                "extracted_jpeg": fingerprint(accepted, scene_root),
                "nht_training_png": fingerprint(Path(camera.image_path), scene_root),
            }
        )
    origin = read_json(scene_root / "source/metadata.json")
    raw_sha = file_sha256(raw_video)
    if (
        Path(origin["configured_source_video"]).name != "tennis_court.mp4"
        or file_sha256(scene_root / "source/video.mp4") != raw_sha
    ):
        raise ValueError("The renamed raw B00 video does not match the scene's source.")
    metadata = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:format_tags",
            "-of",
            "json",
            str(raw_video),
        ],
        text=True,
    )
    media = json.loads(metadata)["format"]
    return {
        "scene_id": SCENE,
        "scene_export": fingerprint(public.scene_path, scene_root),
        "scene_export_schema": "nht_standard_scene_v1",
        "checkpoint": fingerprint(public.checkpoint_path, scene_root),
        "runtime_config": fingerprint(public.runtime_config_path, scene_root),
        "sfm": {
            "reconstruction": fingerprint(
                reconstruction / "sfm/reconstruction.json", scene_root
            ),
            "model_files": [
                fingerprint(p, scene_root)
                for p in sorted((reconstruction / "sfm/model").glob("*.bin"))
            ],
            "camera_export": fingerprint(
                reconstruction / "export/cameras.json", scene_root
            ),
            "scene_from_sfm": public.scene_from_sfm,
            "sfm_from_scene": public.sfm_from_scene,
        },
        "alignment": fingerprint(scene_root / "alignment/alignment.json", scene_root),
        "metric_scene_adapter": asset["alignment"]["metric_scene_adapter"],
        "court_geometry": fingerprint(
            scene_root / "alignment/court-geometry.json", scene_root
        ),
        "source_metadata": fingerprint(scene_root / "source/metadata.json", scene_root),
        "source_video": {
            "original_name": "tennis_court.mp4",
            "current_name": raw_video.name,
            "sha256": raw_sha,
            "duration_seconds": float(media["duration"]),
            "recorded_at_utc": media["tags"]["creation_time"],
            "recording_device": media["tags"]["com.android.model"],
        },
        "frame_extraction": fingerprint(
            reconstruction / "frames/extraction.json", scene_root
        ),
        "frame_manifest": fingerprint(
            reconstruction / "frames/frames.json", scene_root
        ),
        "captured_frames": {"sha256": digest(inputs), "items": inputs},
    }, source_images


def phash(jpeg: bytes) -> np.uint64:
    image = cv2.imdecode(
        np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8
    )
    if image is None:
        raise ValueError("Could not decode a video provenance thumbnail.")
    coefficients = cv2.dct(
        cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    )[:8, :8].ravel()[1:]
    bits = np.packbits(coefficients > np.median(coefficients))
    return np.uint64(int.from_bytes(bits.tobytes(), "big"))


def verify_registry(
    root: Path, registry: Path, captured: Sequence[Path], b00_origin: dict[str, Any]
) -> dict[str, Any]:
    source = TennisCourtEvaluationInput(
        TennisCourtEvaluationSourceConfig("tennis_court_evaluation", root, registry)
    )
    if source.registry["version"] != "real-video-v1" or source.registry["seed"] != 42:
        raise ValueError("Expected the frozen real-video-v1 registry with seed 42.")
    source.image_store.validate(decode=False)
    rows = [
        (i, source.image_store.record(i)["id"]) for i in range(len(source.image_store))
    ]
    ids = {sample for split in source.registry["splits"].values() for sample in split}
    if (
        len(ids) != 8840
        or len(rows) != 8841
        or any(
            not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id(sample)) for sample in ids
        )
    ):
        raise ValueError(
            "The source inventory differs from the pinned TCD distribution."
        )
    if b00_origin["recorded_at_utc"][:10] <= TCD_SNAPSHOT_DATE:
        raise ValueError("B00 recording postdates check failed.")
    source_hashes = np.array(
        [phash(path.read_bytes()) for path in captured], dtype=np.uint64
    )
    near_pairs = []
    min_distance = 63
    for index, sample in rows:
        if sample in ids:
            distances = np.bitwise_count(
                source_hashes ^ phash(source.image_store.jpeg(index))
            )
            min_distance = min(min_distance, int(distances.min()))
            near_pairs.extend(
                {
                    "tcd_sample_id": sample,
                    "b00_frame": captured[i].name,
                    "hamming": int(distances[i]),
                }
                for i in np.flatnonzero(distances <= 6)
            )
    return {
        "registry_sha256": file_sha256(registry),
        "registry_content_sha256": source.registry["sha256"],
        "store_sha256": source.registry["source_sha256"],
        "store_shards_sha256_verified": len(source.image_store.descriptor["shards"]),
        "split_counts": source.registry["summary"],
        "video_overlap": source.registry["video_overlap"],
        "original_dataset": TCD_SOURCE,
        "original_snapshot_date": TCD_SNAPSHOT_DATE,
        "b00_source_recorded_at_utc": b00_origin["recorded_at_utc"],
        "content_screen": {
            "method": "63-bit grayscale low-frequency DCT hash; full images",
            "b00_frames": len(captured),
            "tcd_frames": len(ids),
            "threshold_hamming": 6,
            "min_hamming": min_distance,
            "near_pairs": near_pairs,
        },
    }


def freeze_view(
    view: View, alignment: AlignmentResult, edit: dict[str, Any] | None
) -> dict[str, Any]:
    record = view.record
    camera = SceneCamera.from_dict(record["camera"])
    projection = next(
        court
        for court in record["projection"]["courts"]
        if court["court_instance_id"] == COURT
    )
    if [item["class_id"] for item in projection["classes"]] != list(range(14)):
        raise ValueError(f"Expected KP14 on {view.id}")
    jpeg_sha = hashlib.sha256(view.store.jpeg(view.row)).hexdigest()
    return {
        "base_sample_id": view.id,
        "sample_id": f"{SCENE}:{view.id}",
        "trajectory_id": view.trajectory,
        "trajectory_frame_index": record["trajectory_frame_index"],
        "view_id": record["view_id"],
        "arc_fraction": record["scale"]["arc_fraction"],
        "camera": record["camera"],
        "camera_to_nht_scene": alignment.metric_adapter.nht_from_metric_camera(
            camera.camera_to_scene
        ).to_list(),
        "target_court": record["target_court"],
        "target_projection": projection,
        "sparse_row_sha256": digest(record),
        "a0_jpeg": {"store": view.path, "row": view.row, "sha256": jpeg_sha},
        "edit": edit,
    }


def subset(publication: Path, rows: Sequence[View], split: str) -> dict[str, Any]:
    return {
        "schema": "court_dataset_subset_v1",
        "source_manifest": publication.name,
        "source_manifest_sha256": file_sha256(publication),
        "selection_seed": SEED,
        "split": split,
        "samples": [{"scene_id": SCENE, "sample_id": view.id} for view in rows],
    }


def audit(train: list[dict[str, Any]]) -> dict[str, Any]:
    edited = [row for row in train if row["edit"] is not None]
    edit_weather = Counter(
        (r["edit"]["weather"]["kind"], r["edit"]["weather"]["strength"]) for r in edited
    )
    edit_sun = Counter(
        tuple(
            r["edit"]["sun"][key]
            for key in ("azimuth_deg", "elevation_deg", "relative_direct_irradiance")
        )
        for r in edited
    )
    if set(edit_weather.values()) != {256} or Counter(edit_sun.values()) != {
        28: 20,
        29: 16,
    }:
        raise ValueError("Frozen appearance allocations are imbalanced.")
    by_trajectory = Counter(row["trajectory_id"] for row in train)
    edit_by_trajectory = Counter(row["trajectory_id"] for row in edited)
    if any(
        abs(2 * edit_by_trajectory[key] - count) > 1
        for key, count in by_trajectory.items()
    ):
        raise ValueError("Appearance selection is not balanced per trajectory.")

    def distributions(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "trajectory": dict(Counter(row["trajectory_id"] for row in rows)),
            "focal_px": dict(
                Counter(str(row["camera"]["intrinsics"][0]) for row in rows)
            ),
            "renderer_visible_kp_count": dict(
                Counter(
                    str(
                        sum(
                            int(p["renderer_visible"])
                            for p in row["target_projection"]["classes"]
                        )
                    )
                    for row in rows
                )
            ),
        }

    return {
        "edited": distributions(edited),
        "all": distributions(train),
        "weather_counts": {
            f"{kind}-{strength}": n for (kind, strength), n in edit_weather.items()
        },
        "sun_counts": {
            f"{az}/{height}/{power}": n for (az, height, power), n in edit_sun.items()
        },
    }


def prepare(args: argparse.Namespace, destination: Path) -> None:
    source = args.source_pool.resolve(strict=True)
    pool = destination / "pool"
    publication, renderer = publish_reused_pool(source, pool)
    cohorts = select_views(source, publication)
    scene = read_json(publication)["scenes"][0]
    asset = read_json(contained(pool, scene["asset_manifest_path"]))
    alignment = AlignmentResult.from_dict(asset["alignment"])
    provenance, captured = scene_evidence(
        args.scene_root.resolve(strict=True), args.raw_video, asset
    )
    print(
        "Public NHT export, unchanged B00 caches and 491 captured frames verified.",
        flush=True,
    )
    tcd = destination / "tcd"
    shutil.copytree(args.real_store, tcd, copy_function=os.link)
    registry = destination / "registry.json"
    shutil.copyfile(args.registry, registry)
    real = verify_registry(tcd, registry, captured, provenance["source_video"])
    print("Real registry, shards and B00 similarity screen verified.", flush=True)
    edits = {
        "train": assignments("train", edited_half(cohorts["train"])),
        "calibration": assignments("calibration", cohorts["calibration"]),
        "stress": assignments("stress", cohorts["stress"]),
        "fit_val": {},
    }
    samples = {
        role: [freeze_view(view, alignment, edits[role].get(view.id)) for view in rows]
        for role, rows in cohorts.items()
    }
    train = pool / "A0.train.subset.json"
    val = pool / "common.val.subset.json"
    train_sha = write_json(train, subset(publication, cohorts["train"], "train"))
    val_sha = write_json(val, subset(publication, cohorts["fit_val"], "val"))
    stress_sha = write_json(
        pool / "stress.val.subset.json", subset(publication, cohorts["stress"], "val")
    )
    target = samples["train"][0]["target_court"]["binding"]
    manifest = {
        "schema": "court_weather_sun_view_manifest_v1",
        "version": "b00-court-weather-sun-v1",
        "selection_seed": SEED,
        "original_pool": {
            "source_manifest": source.name,
            "sha256": file_sha256(source),
            "generation_seed": read_json(source)["generation_seed"],
            "train_and_holdout_order": {
                split: file_sha256(source.parent / f"scene-1.{split}.subset.json")
                for split in ("train", "val")
            },
        },
        "b00_pool": fingerprint(publication, destination),
        "scene": provenance,
        "target_court": {"binding": target, "sha256": digest(target)},
        "target_contract": {
            "kp": "synthetic_camera_view_kp14_v3_target_court",
            "seg": SEGMENTATION_TARGET_SCHEMA,
            "line": LINE_TARGET_SCHEMA,
            "semantic_line": SEMANTIC_LINE_TARGET_SCHEMA,
            "pose": "raw_pose10d from camera intrinsics, metric camera pose and target-court binding",
            "edit_visibility": "reference A0 v3 masks and ignore policy remain fixed across conditions",
            "render_crop_resize": "none, full native 959x539 pixel-center raster",
            "training_resize": "train_data_scaling pose_safe isotropic long-side 512 and patch padding",
            "camera_convention": "OpenCV +X right, +Y down, +Z forward; metric camera_to_scene in metres",
        },
        "edit_contract": {
            "weather_shared": {
                "original_lighting_and_background": True,
                "strength_calibration": None,
            },
            "sun_shared": {
                "direction_axes": "court-000 +X toward +Y; +Z up; direction to light",
                "hdr": None,
                "sun_disk_width": None,
                "sky_and_color_temperature": None,
                "exposure_white_balance_tonemap": None,
            },
            "generators": {
                "A0": {"status": "published", **renderer},
                **{
                    name: {
                        "status": "pending",
                        "generator_commit": None,
                        "dependencies": None,
                        "weights": None,
                        "settings": None,
                        "training_image_hashes": None,
                        "failure_ids": None,
                    }
                    for name in ("W1", "W2", "S1", "S2")
                },
            },
        },
        "selection_files": {
            "train": {"path": "pool/A0.train.subset.json", "sha256": train_sha},
            "fit_val": {"path": "pool/common.val.subset.json", "sha256": val_sha},
            "stress_a0": {"path": "pool/stress.val.subset.json", "sha256": stress_sha},
        },
        "samples": samples,
    }
    frozen_sha = write_json(destination / "view-manifest.json", manifest)
    print("Validating A0 through the Court training input.", flush=True)
    a0 = SyntheticCourtDatasetSubsetInput(
        SyntheticCourtDatasetSubsetSourceConfig(
            "synthetic_court_dataset_subset",
            "v3",
            "target_court",
            train,
            val,
            appearance_manifest=None,
        )
    )
    identity = verify_identity(a0, samples["train"], train_sha)
    counts = {
        key: {
            "images": len(rows),
            "trajectories": len({row["trajectory_id"] for row in rows}),
            "ordered_ids_sha256": digest([row["sample_id"] for row in rows]),
        }
        for key, rows in samples.items()
    }
    write_json(
        destination / "foundation.json",
        {
            "view_manifest_sha256": frozen_sha,
            "selection_files": manifest["selection_files"],
            "b00_pool": manifest["b00_pool"],
            "original_pool": manifest["original_pool"],
            "counts": counts,
            "cohort_trajectory_overlap": 0,
            "a0_reused_images": len(a0.records("train")),
            "identity_replacement": identity,
            "assignment_audit": audit(samples["train"]),
            "real": real,
            "b00_source_video": provenance["source_video"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-pool",
        "scene-root",
        "raw-video",
        "real-store",
        "registry",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".court-weather-sun-") as staging:
        stage = Path(staging) / "inputs"
        stage.mkdir()
        prepare(args, stage)
        stage.rename(output)
    print(f"Published {output}", flush=True)
    print(
        f"view-manifest SHA-256 {file_sha256(output / 'view-manifest.json')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
