"""Export pinned B00 cameras and sparse points for independent renderers."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.synthetic_data_generation.alignment.contracts import (
    AlignmentResult,
    MetricSceneAdapter,
)
from src.synthetic_data_generation.dataset.court.scale.publication import (
    contained,
    read_json,
)
from src.synthetic_data_generation.reconstruction.scene_export import (
    NHT_CAMERA_COORDINATE_CONVENTION,
    NHT_PIXEL_COORDINATE_CONVENTION,
    StandardSceneExport,
    validate_standard_scene_export,
)
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera
from src.utils.data.image_record_store import file_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import save_json_atomic

VIEW_SCHEMA = "court_weather_sun_view_manifest_v1"
VIEW_COUNTS = {"train": 2048, "calibration": 32, "stress": 32}
RASTER_SIZE = (959, 539)
SUN_REFERENCE_COURT = "court-000"
COORDINATES = {
    "world": "NHT normalized scene, in NHT scene units",
    "camera": NHT_CAMERA_COORDINATE_CONVENTION,
    "pixels": NHT_PIXEL_COORDINATE_CONVENTION,
    "extrinsics": "x_camera = R_w2c @ x_world + t_w2c",
}

Json = dict[str, Any]
Float64: TypeAlias = NDArray[np.float64]


def load_views(path: Path, expected_sha256: str) -> Json:
    document: Json = read_pinned_json(path, expected_sha256)
    if (
        document.get("schema") != VIEW_SCHEMA
        or document["scene"]["scene_id"] != "B00"
        or document["target_court"]["binding"]["court_instance_id"]
        != SUN_REFERENCE_COURT
    ):
        raise ValueError("Expected a frozen B00 court-000 view manifest.")
    return document


def pinned_file(root: Path, record: Json) -> Path:
    path: Path = contained(root, record["path"])
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"Pinned file hash changed: {path}")
    return path


def load_alignment(scene_root: Path, scene: Json) -> AlignmentResult:
    path = contained(scene_root, scene["alignment"]["path"])
    raw = read_pinned_json(path, scene["alignment"]["sha256"])
    alignment = AlignmentResult.from_dict(raw)
    if alignment.metric_adapter.to_dict() != scene["metric_scene_adapter"]:
        raise ValueError("The frozen metric adapter disagrees with the alignment.")
    return alignment


@contextmanager
def new_output(output: Path, *input_roots: Path) -> Iterator[Path]:
    destination = output.resolve()
    if any(destination.is_relative_to(root.resolve()) for root in input_roots):
        raise ValueError("Output must be outside the frozen input directories.")
    if output.is_symlink() or destination.exists():
        raise FileExistsError(f"Output already exists: {output}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def output_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _point_cloud_pin(view_manifest: Path, document: Json, scene_path: Path) -> Json:
    # The foundation pins the points through its pool asset receipt.
    pool_pin = document["b00_pool"]
    pool_path = contained(view_manifest.parent, pool_pin["path"])
    pool = read_pinned_json(pool_path, pool_pin["sha256"])
    (entry,) = (item for item in pool["scenes"] if item["scene_id"] == "B00")
    asset_path = contained(pool_path.parent, entry["asset_manifest_path"])
    asset = read_pinned_json(asset_path, entry["asset_manifest_sha256"])
    source_root = Path(asset["source_scene_path"]).parents[2]
    point_ref = read_json(scene_path)["point_cloud"]["path"]
    original = Path(asset["source_scene_path"]).parent / point_ref
    (record,) = (item for item in asset["files"] if Path(item["path"]) == original)
    return {
        "path": original.relative_to(source_root).as_posix(),
        "sha256": record["sha256"],
    }


@dataclass(frozen=True)
class CapturedImage:
    camera: SceneCamera
    name: str
    split: str
    source_pin: Json


def captured_images(
    public: StandardSceneExport, camera_path: Path, scene: Json, scene_root: Path
) -> list[CapturedImage]:
    rows = read_json(camera_path)["cameras"]
    pins = scene["captured_frames"]["items"]
    cameras = public.cameras
    if len(rows) != len(pins) or len(rows) != len(cameras):
        raise ValueError("The pinned captured image inventory has changed.")

    images = []
    for camera, row, pin in zip(cameras, rows, pins, strict=True):
        if (
            row["camera_id"] != camera.camera_id
            or pin["camera_id"] != camera.camera_id
            or pin["source_frame_index"] != camera.source_frame_index
        ):
            raise ValueError("The pinned captured image IDs or order have changed.")
        source_pin = pin["nht_training_png"]
        source = contained(scene_root, source_pin["path"])
        if source != Path(camera.image_path) or source.suffix != ".png":
            raise ValueError(f"Captured image reference changed: {camera.camera_id}")
        if (camera.width, camera.height) != RASTER_SIZE:
            raise ValueError(f"Unexpected B00 image raster: {camera.camera_id}")
        images.append(CapturedImage(camera, source.name, row["split"], source_pin))
    if len({image.name for image in images}) != len(images):
        raise ValueError("Captured COLMAP image names must be unique.")
    if Counter(image.split for image in images) != {"train": 429, "validation": 62}:
        raise ValueError(
            "Expected the B00 capture split of 429 train and 62 validation."
        )
    return images


def _pinhole(camera: SceneCamera) -> tuple[int, int, float, float, float, float]:
    fx, skew, cx, y_skew, fy, cy, k20, k21, scale = camera.intrinsics
    if (skew, y_skew, k20, k21, scale) != (0.0, 0.0, 0.0, 0.0, 1.0):
        raise ValueError(f"Unsupported COLMAP PINHOLE intrinsics: {camera.camera_id}")
    return camera.width, camera.height, fx, fy, cx, cy


def write_colmap(
    sparse: Path, images: Sequence[CapturedImage], points: Float64
) -> None:
    """Write per-image poses and seed points with empty observation tracks."""
    sparse.mkdir(parents=True)
    intrinsics: dict[tuple[int, int, float, float, float, float], int] = {}
    with (sparse / "images.txt").open("w", encoding="utf-8") as stream:
        stream.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[]\n")
        for image_id, image in enumerate(images, 1):
            camera = image.camera
            pinhole = _pinhole(camera)
            camera_id = intrinsics.setdefault(pinhole, len(intrinsics) + 1)
            w2c = camera.camera_to_scene.inverse().matrix()
            quat = Rotation.from_matrix(w2c[:3, :3]).as_quat(
                canonical=True, scalar_first=True
            )
            pose = " ".join(format(x, ".17g") for x in (*quat, *w2c[:3, 3]))
            stream.write(f"{image_id} {pose} {camera_id} {image.name}\n\n")

    with (sparse / "cameras.txt").open("w", encoding="utf-8") as stream:
        stream.write("# CAMERA_ID MODEL WIDTH HEIGHT FX FY CX CY\n")
        for (width, height, *values), camera_id in intrinsics.items():
            params = " ".join(format(x, ".17g") for x in values)
            stream.write(f"{camera_id} PINHOLE {width} {height} {params}\n")

    colors = np.rint(points[:, 3:6] * 255).astype(np.uint8)
    np.savetxt(
        sparse / "points3D.txt",
        np.column_stack(
            (
                np.arange(1, len(points) + 1),
                points[:, :3],
                colors,
                np.zeros(len(points)),
            )
        ),
        fmt=("%d", "%.17g", "%.17g", "%.17g", "%d", "%d", "%d", "%d"),
        header="POINT3D_ID X Y Z R G B ERROR TRACK[]",
    )

    names = ("x", "y", "z", "nx", "ny", "nz", "red", "green", "blue")
    vertices: NDArray[np.void] = np.zeros(
        len(points),
        dtype=[(n, "<f4") for n in names[:6]] + [(n, "u1") for n in names[6:]],
    )
    for name, values in zip(names[:3], points[:, :3].T, strict=True):
        vertices[name] = values
    for name, values in zip(names[6:], colors.T, strict=True):
        vertices[name] = values
    with (sparse / "points3D.ply").open("wb") as stream:
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(points)}",
        ]
        header.extend(f"property float {name}" for name in names[:6])
        header.extend(f"property uchar {name}" for name in names[6:])
        stream.write(("\n".join([*header, "end_header"]) + "\n").encode("ascii"))
        vertices.tofile(stream)


def _data_lines(path: Path) -> Iterator[list[str]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            yield line.split()


def verify_projections(
    sparse: Path, images: Sequence[CapturedImage], xyz: Float64
) -> Json:
    """Read the COLMAP text and compare with the pinned NHT camera definitions."""
    written_xyz = np.loadtxt(sparse / "points3D.txt", usecols=(1, 2, 3), ndmin=2)
    if not np.array_equal(written_xyz, xyz):
        raise ValueError("The exported point coordinates differ from the NHT points.")
    pinholes = {
        int(camera_id): (model, int(width), int(height), *map(float, params))
        for camera_id, model, width, height, *params in _data_lines(
            sparse / "cameras.txt"
        )
    }

    max_pixel = max_depth = max_position = 0.0
    in_frame = in_front = 0
    for image, tokens in zip(images, _data_lines(sparse / "images.txt"), strict=True):
        _, *pose, camera_id, name = tokens
        camera = image.camera
        if name != image.name or pinholes[int(camera_id)] != (
            "PINHOLE",
            *_pinhole(camera),
        ):
            raise ValueError(f"COLMAP raster or calibration changed: {image.name}")
        quat_wxyz = np.asarray(pose[:4], dtype=np.float64)
        rotation = Rotation.from_quat(quat_wxyz, scalar_first=True).as_matrix()
        translation = np.asarray(pose[4:], dtype=np.float64)
        c2w = camera.camera_to_scene.matrix()
        expected = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
        actual = written_xyz @ rotation.T + translation
        error = np.abs(actual - expected)
        max_depth = max(max_depth, float(error[:, 2].max()))
        max_position = max(max_position, float(error.max()))

        front = expected[:, 2] > 0
        in_front += int(front.sum())
        if np.any(actual[front, 2] <= 0):
            raise ValueError(f"COLMAP depth sign changed: {image.name}")
        _, width, height, fx, fy, cx, cy = pinholes[int(camera_id)]
        expected_front = expected[front]
        k = np.asarray(camera.intrinsics).reshape(3, 3)
        projected = expected_front @ k.T
        uv = projected[:, :2] / projected[:, 2:]
        visible = ((uv >= 0) & (uv < (width, height))).all(axis=1)
        in_frame += int(visible.sum())
        emitted = actual[front][visible]
        if emitted.size:
            emitted_uv = emitted[:, :2] / emitted[:, 2:] * (fx, fy) + (cx, cy)
            max_pixel = max(
                max_pixel, float(np.linalg.norm(emitted_uv - uv[visible], axis=1).max())
            )
    if in_frame == 0 or max_position > 1e-9 or max_pixel > 1e-6:
        raise ValueError("The exported B00 projection exceeds the numeric tolerance.")
    return {
        "camera_point_pairs": len(images) * len(xyz),
        "positive_depth_pairs": in_front,
        "in_frame_pairs": in_frame,
        "max_in_frame_projection_error_px": max_pixel,
        "max_camera_z_error_nht": max_depth,
        "max_camera_coordinate_abs_error_nht": max_position,
    }


def synthetic_camera(row: Json, metric_adapter: MetricSceneAdapter) -> Json:
    camera = SceneCamera.from_dict(row["camera"])
    _pinhole(camera)
    if camera.camera_id != row["base_sample_id"]:
        raise ValueError(f"Frozen camera ID does not match: {row['base_sample_id']}")
    if (camera.width, camera.height) != RASTER_SIZE:
        raise ValueError(f"Unexpected synthetic raster: {row['base_sample_id']}")
    if row["target_court"]["binding"]["court_instance_id"] != SUN_REFERENCE_COURT:
        raise ValueError(f"Unexpected target court: {row['base_sample_id']}")
    pose = RigidTransform(tuple(row["camera_to_nht_scene"]))
    expected = metric_adapter.nht_from_metric_camera(camera.camera_to_scene)
    if not np.allclose(pose.values, expected.values, rtol=0, atol=1e-10):
        raise ValueError(
            f"Frozen NHT pose differs from the metric pose: {row['base_sample_id']}"
        )
    w2c = pose.inverse().matrix()
    return {
        "base_sample_id": row["base_sample_id"],
        "width": camera.width,
        "height": camera.height,
        "K": np.asarray(camera.intrinsics).reshape(3, 3).tolist(),
        "R_w2c": w2c[:3, :3].tolist(),
        "t_w2c": w2c[:3, 3].tolist(),
    }


def prepare(view_manifest: Path, view_sha: str, scene_root: Path, output: Path) -> Json:
    view_manifest = view_manifest.resolve(strict=True)
    scene_root = scene_root.resolve(strict=True)
    document = load_views(view_manifest, view_sha)
    scene = document["scene"]
    sfm = scene["sfm"]
    scene_path = pinned_file(scene_root, scene["scene_export"])
    camera_path = pinned_file(scene_root, sfm["camera_export"])
    alignment = load_alignment(scene_root, scene)
    provenance_pins = [
        scene["checkpoint"],
        scene["runtime_config"],
        sfm["reconstruction"],
        *sfm["model_files"],
        _point_cloud_pin(view_manifest, document, scene_path),
    ]
    for pin in provenance_pins:
        pinned_file(scene_root, pin)
    public = validate_standard_scene_export(scene_path)
    if public.scene_id != "B00" or camera_path != public.export_root / "cameras.json":
        raise ValueError(
            "The pinned camera inventory does not belong to the B00 export."
        )
    images = captured_images(public, camera_path, scene, scene_root)

    with new_output(output, scene_root, view_manifest.parent) as stage:
        (stage / "images").mkdir()
        splits = []
        for image_id, image in enumerate(images, 1):
            shutil.copyfile(image.camera.image_path, stage / "images" / image.name)
            splits.append(
                {
                    "camera_id": image.camera.camera_id,
                    "source_frame_index": image.camera.source_frame_index,
                    "colmap_image_id": image_id,
                    "image": image.name,
                    "split": image.split,
                }
            )
        save_json_atomic(
            {"schema": "court_weather_sun_captured_splits_v1", "images": splits},
            stage / "captured-splits.json",
        )
        sparse = stage / "sparse/0"
        points = public.points_scene.astype(np.float64)
        write_colmap(sparse, images, points)
        projection = verify_projections(sparse, images, points[:, :3])

        seen: set[str] = set()
        for split, count in VIEW_COUNTS.items():
            cameras = [
                synthetic_camera(row, alignment.metric_adapter)
                for row in document["samples"][split]
            ]
            ids = {camera["base_sample_id"] for camera in cameras}
            if len(cameras) != count or len(ids) != count or seen & ids:
                raise ValueError(
                    f"Unexpected size or duplicate synthetic view in {split}."
                )
            seen.update(ids)
            save_json_atomic(
                {
                    "schema": "court_weather_sun_cameras_v1",
                    "scene_id": "B00",
                    "split": split,
                    "coordinates": COORDINATES,
                    "view_manifest_sha256": view_sha,
                    "cameras": cameras,
                },
                stage / f"cameras/{split}.json",
            )

        files = output_hashes(stage)
        for image in images:
            if files[f"images/{image.name}"] != image.source_pin["sha256"]:
                raise ValueError(f"Captured image hash changed: {image.name}")
        manifest = {
            "schema": "court_weather_sun_scene_v1",
            "scene_id": "B00",
            "coordinates": COORDINATES,
            "nht_scene_units_per_metre": alignment.metric_adapter.nht_scene_units_per_metre,
            "inputs": {
                "view_manifest": {"path": str(view_manifest), "sha256": view_sha},
                "scene_root": str(scene_root),
                "scene_files": [
                    scene["scene_export"],
                    sfm["camera_export"],
                    scene["alignment"],
                    *provenance_pins,
                    *(image.source_pin for image in images),
                ],
                "b00_pool": document["b00_pool"],
            },
            "captured_split_counts": dict(Counter(image.split for image in images)),
            "synthetic_split_counts": VIEW_COUNTS,
            "point_count": public.point_count,
            "projection_check": projection,
            "files": files,
        }
        save_json_atomic(manifest, stage / "scene-manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view-manifest", type=Path, required=True)
    parser.add_argument("--view-manifest-sha256", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(
        args.view_manifest, args.view_manifest_sha256, args.scene_root, args.output
    )
    path = args.output.resolve() / "scene-manifest.json"
    print(
        json.dumps(
            {
                "path": str(path),
                "sha256": file_sha256(path),
                "projection_check": manifest["projection_check"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
