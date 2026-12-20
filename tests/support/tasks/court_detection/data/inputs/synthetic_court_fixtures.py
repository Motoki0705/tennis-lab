from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, cast

import numpy as np
from PIL import Image

from src.tasks.court_detection.configuration import SyntheticCourtSourceConfig
from src.tasks.court_detection.data.inputs.synthetic_court import SyntheticCourtInput
from src.utils.schema.court import (
    CAMERA_VIEW_HALF_TURN_INDEX,
    COURT_KP_NAMES,
    OPPOSITE_COURT_END_INDEX,
)

_IDENTITY_PHYSICAL = tuple(range(14))


_OPPOSITE_PHYSICAL = OPPOSITE_COURT_END_INDEX


_CAMERA_VIEW_PHYSICAL = CAMERA_VIEW_HALF_TURN_INDEX


def _target(court_id: str = "court-b") -> dict[str, object]:
    return {
        "binding": {
            "court_instance_id": court_id,
            "candidate_id": f"candidate-{court_id}",
            "scene_from_court": [
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
            "selection_seed": 761,
        },
        "resolution_policy": "nearest_camera",
        "camera_to_court_center_distance_m": 10.0,
    }


def _camera(sample_id: str, sample_index: int) -> dict[str, object]:
    return {
        "camera_id": sample_id,
        "source_frame_index": sample_index,
        "width": 64,
        "height": 48,
        "intrinsics": [50.0, 0.0, 31.5, 0.0, 50.0, 23.5, 0.0, 0.0, 1.0],
        "camera_to_scene": [
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
        "image_path": f"generated/{sample_id}.png",
    }


def _court(
    court_id: str,
    *,
    physical_order: tuple[int, ...],
    x_offset: float,
    all_invisible: bool = False,
    camera_view_uv: bool = False,
) -> dict[str, object]:
    classes: list[dict[str, object]] = []
    for class_id, (class_name, physical_index) in enumerate(
        zip(COURT_KP_NAMES[:14], physical_order, strict=True)
    ):
        in_front = not (court_id == "court-a" and class_id == 0)
        in_frame = not all_invisible and not (court_id == "court-a" and class_id == 2)
        renderer_visible = not (court_id == "court-a" and class_id == 1)
        point = {
            "physical_index": physical_index,
            "uv": [
                (
                    float(5 + class_id * 2) + x_offset
                    if camera_view_uv
                    else float(5 + (physical_index % 4) * 10) + x_offset
                ),
                float(5 + (physical_index // 4) * 10),
            ],
            "camera_depth_m": 10.0,
            "scene_xyz_m": [float(physical_index), x_offset, 0.0],
            "in_front": in_front,
            "in_frame": in_frame,
            "renderer_visible": renderer_visible,
        }
        classes.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "renderer_visible": renderer_visible,
                "points": [point],
            }
        )
    return {
        "court_instance_id": court_id,
        "coverage_mode": "full",
        "classes": classes,
    }


def _projection(
    sample_id: str,
    *,
    court_order: tuple[str, str] = ("court-a", "court-b"),
    invisible_court_id: str | None = None,
    schema: Literal["v2", "v3"] = "v3",
) -> dict[str, object]:
    court_specs = {
        "court-a": (_IDENTITY_PHYSICAL, 0.0),
        "court-b": (
            _OPPOSITE_PHYSICAL if schema == "v2" else _CAMERA_VIEW_PHYSICAL,
            2.0,
        ),
    }
    courts = [
        _court(
            court_id,
            physical_order=court_specs[court_id][0],
            x_offset=court_specs[court_id][1],
            all_invisible=court_id == invisible_court_id,
            camera_view_uv=schema == "v3",
        )
        for court_id in court_order
    ]
    visible_names = list(COURT_KP_NAMES[:14])
    visible_count = sum(
        cast(bool, semantic["renderer_visible"])
        for court in courts
        for semantic in cast(list[dict[str, object]], court["classes"])
    )
    return {
        "camera_id": sample_id,
        "resolution": [64, 48],
        "coverage_modes": ["full", "full"],
        "visible_class_names": visible_names,
        "visible_point_count": visible_count,
        "courts": courts,
    }


def _write_v3_dataset(
    root: Path,
    *,
    court_order: tuple[str, str] = ("court-a", "court-b"),
    target_court_id: str = "court-b",
    invisible_court_id: str | None = None,
    schema: Literal["v2", "v3"] = "v3",
) -> tuple[Path, dict[str, object]]:
    dataset_root = root / "B00" / "datasets" / "court"
    records: list[dict[str, object]] = []
    for sample_index, split in enumerate(("train", "validation", "test")):
        sample_id = f"sample-{split}"
        relative = Path("samples") / sample_id
        sample_root = dataset_root / relative
        sample_root.mkdir(parents=True, exist_ok=True)
        np.save(sample_root / "rgb.npy", np.full((48, 64, 3), 0.5, np.float32))
        np.save(sample_root / "alpha.npy", np.ones((48, 64, 1), np.float32))
        np.save(sample_root / "depth.npy", np.ones((48, 64, 1), np.float32))
        Image.new("RGB", (64, 48)).save(sample_root / "rgb.png")
        Image.new("L", (64, 48)).save(sample_root / "alpha.png")
        projection = _projection(
            sample_id,
            court_order=court_order,
            invisible_court_id=invisible_court_id,
            schema=schema,
        )
        target = _target(target_court_id)
        camera = _camera(sample_id, sample_index)
        metadata = {"fixture": True}
        labels = {
            "schema": f"canonical_court_sample_{schema}",
            "sample_index": sample_index,
            "sample_id": sample_id,
            "trajectory_group_id": f"group-{split}",
            "trajectory_id": f"trajectory-{split}",
            "view_id": "view-a",
            "trajectory_frame_index": 0,
            "split": split,
            "camera": camera,
            "projection": projection,
            "target_court": target,
            "metadata": metadata,
        }
        (sample_root / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
        records.append(
            {
                "sample_index": sample_index,
                "sample_id": sample_id,
                "trajectory_group_id": f"group-{split}",
                "trajectory_id": f"trajectory-{split}",
                "view_id": "view-a",
                "trajectory_frame_index": 0,
                "split": split,
                "shard_id": "shard-a",
                "width": 64,
                "height": 48,
                "camera": camera,
                "projection": projection,
                "target_court": target,
                "directory": relative.as_posix(),
                "rgb": (relative / "rgb.npy").as_posix(),
                "rgb_preview": (relative / "rgb.png").as_posix(),
                "alpha": (relative / "alpha.npy").as_posix(),
                "alpha_preview": (relative / "alpha.png").as_posix(),
                "depth": (relative / "depth.npy").as_posix(),
                "depth_coordinate_space": "metric_scene_metres",
                "labels": (relative / "labels.json").as_posix(),
                "metadata": metadata,
            }
        )
    manifest: dict[str, object] = {
        "schema": f"canonical_court_dataset_{schema}",
        "status": "completed",
        "scene_id": "B00",
        "profile": f"{schema}-fixture",
        "seed": 761,
        "sampling_policy": {},
        "metadata_fields": [],
        "trajectory_groups": [],
        "samples": records,
        "rejected_samples": [],
        "metrics": {},
        "diagnostics": [],
    }
    manifest_path = dataset_root / "dataset.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, manifest


def _input(
    root: Path,
    *,
    schema: Literal["v1", "v2", "v3"] = "v3",
    court_scope: Literal["all_courts", "target_court"] = "target_court",
) -> SyntheticCourtInput:
    return SyntheticCourtInput(
        SyntheticCourtSourceConfig(
            kind="synthetic_court",
            schema=cast(Literal["v3"], schema),
            court_scope=cast(Literal["target_court"], court_scope),
            workspace_root=root,
            scene_ids=("B00",),
        ),
    )
