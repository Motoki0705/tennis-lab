"""Pass frozen B00 views to the WeatherEdit fork and composite its layers."""

from __future__ import annotations

import argparse
import os
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from composite import ColorSpace, composite_weather
from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg
from PIL import Image
from qa_anchors import _scene_json

from src.synthetic_data_generation.alignment.contracts import AlignmentResult
from src.synthetic_data_generation.dataset.court.scale.publication import (
    contained,
    read_json,
)
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic
from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH

MANIFEST_SHA = "a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b"
MAX_GPU_MIB = 13 * 1024
APRON_M = 3.0
SOURCE_SIDE = 7.0
RECIPE_KEYS = {"count", "scale_factor", "opacity_factor"}
PROXY_DEFINITION = "court_aligned_floor_tsdf_structures_no_net_v1"
PROXY_MISS_POLICY = "positive_infinity_no_geometry_clip"
UNKNOWN, HIT, SKY = 0, 1, 2


def _transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    transformed: np.ndarray = points @ matrix[:3, :3].T + matrix[:3, 3]
    return transformed


def scene_geometry(views: FrozenViews, scene_root: Path) -> dict[str, Any]:
    """Derive one metre box in court-000 from the accepted courts and cameras."""
    alignment = AlignmentResult.from_dict(_scene_json(views, scene_root, "alignment"))
    runtime = _scene_json(views, scene_root, "runtime_config")
    if (
        views.document["scene"]["metric_scene_adapter"]
        != alignment.metric_adapter.to_dict()
    ):
        raise ValueError("Frozen metric scene adapter disagrees with alignment.")
    nht_from_metric = alignment.metric_adapter.nht_matrix()
    court_transforms = {
        court.court_instance_id: nht_from_metric @ court.scene_from_court.matrix()
        for court in alignment.layout.courts
    }
    nht_from_court = court_transforms["court-000"]
    court_from_nht = np.linalg.inv(nht_from_court)
    corners = np.array(
        list(
            product(
                (-HALF_DOUBLES_WIDTH, HALF_DOUBLES_WIDTH),
                (-HALF_LENGTH, HALF_LENGTH),
                (0.0,),
            )
        )
    )
    court_corners = np.concatenate(
        [
            _transform_points(court_from_nht @ transform, corners)
            for transform in court_transforms.values()
        ]
    )
    camera_centres = np.array(
        [
            np.asarray(row["camera_to_nht_scene"]).reshape(4, 4)[:3, 3]
            for role in ("train", "calibration", "stress")
            for row in views.rows(role)
        ]
    )
    support = np.concatenate(
        (court_corners, _transform_points(court_from_nht, camera_centres))
    )
    low, high = support.min(axis=0), support.max(axis=0)
    low[:2] -= APRON_M
    high[:2] += APRON_M
    low[2] = min(0.0, float(court_corners[:, 2].min()))
    high[2] = max(8.0, high[2] + 6.0)
    return {
        "vendor_scene": {
            "minimum_m": low.tolist(),
            "maximum_m": high.tolist(),
            "nht_from_court": nht_from_court.ravel().tolist(),
            "source_unit_m": float(max(high[:2] - low[:2]) / SOURCE_SIDE),
        },
        "court_transforms": {
            key: value.ravel().tolist() for key, value in court_transforms.items()
        },
        "near_z": runtime["near_plane"],
        "far_z": runtime["far_plane"],
        "nht_scene_units_per_metre": alignment.metric_adapter.nht_scene_units_per_metre,
    }


def camera_rays(width: int, height: int, k: np.ndarray) -> np.ndarray:
    """Return OpenCV camera rays normalized to camera z = 1 at pixel centres."""
    v, u = np.indices((height, width), dtype=np.float64)
    rays: np.ndarray = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(k).T
    return rays


def court_plane_depth(
    rays: np.ndarray,
    camera_to_nht_scene: np.ndarray,
    nht_from_court: np.ndarray,
    near_z: float,
    far_z: float,
) -> np.ndarray:
    """Diagnostic half-space hits for one bounded court floor, in NHT camera Z."""
    court_from_camera = np.linalg.solve(nht_from_court, camera_to_nht_scene)
    origin = court_from_camera[:3, 3]
    directions = rays @ court_from_camera[:3, :3].T
    down = directions[..., 2] < -1e-12
    z = np.divide(-origin[2], directions[..., 2], out=np.zeros(down.shape), where=down)
    hit_x = origin[0] + directions[..., 0] * z
    hit_y = origin[1] + directions[..., 1] * z
    hit = (
        down
        & (z >= near_z)
        & (z <= far_z)
        & (np.abs(hit_x) <= HALF_DOUBLES_WIDTH + APRON_M)
        & (np.abs(hit_y) <= HALF_LENGTH + APRON_M)
    )
    depth: np.ndarray = np.where(hit, z, np.inf).astype(np.float32)
    return depth


def vendor_view(
    row: dict[str, Any], scene: dict[str, Any], proxy_z: Path
) -> dict[str, Any]:
    camera = row["camera"]
    return {
        "id": row["base_sample_id"],
        "width": camera["width"],
        "height": camera["height"],
        "K": camera["intrinsics"],
        "camera_to_scene": row["camera_to_nht_scene"],
        "near_z": scene["near_z"],
        "far_z": scene["far_z"],
        "proxy_z": str(proxy_z.resolve()),
    }


def checked_recipe(value: dict[str, Any]) -> dict[str, Any]:
    if (
        value.keys() - {"opacity_rule"} != RECIPE_KEYS
        or value.get("opacity_rule", "linear") not in ("linear", "optical_depth")
        or type(value["count"]) is not int
        or value["count"] <= 0
        or not all(
            type(value[key]) in (int, float)
            and np.isfinite(value[key])
            and value[key] > 0
            for key in ("scale_factor", "opacity_factor")
        )
    ):
        raise ValueError(
            "Expected a positive count, scale_factor and opacity_factor with a known opacity rule."
        )
    return value


def render_layers(
    vendor_root: Path,
    work: Path,
    vendor_scene: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not os.getenv("TENNIS_RUN_ID"):
        raise ValueError("WeatherEdit CUDA rendering requires a training-queue job.")
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    fork = vendor_root / "WeatherEdit" / "General_Scene"
    output = work / "layers"
    request = work / "request.json"
    save_json_atomic(
        {
            "schema": "weatheredit_court_layer_request_v1",
            "output_directory": str(output),
            "weather_config": str(fork / "weather_config.json"),
            "max_gpu_mib": MAX_GPU_MIB,
            "scene": vendor_scene,
            "views": rows,
        },
        request,
    )
    subprocess.run(
        [
            str(vendor_root / "venv/bin/python"),
            str(fork / "court_weather_render.py"),
            "--request",
            str(request),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    report: dict[str, Any] = read_json(output / "render.json")
    expected = [(row["id"], row["id"] + ".npz") for row in rows]
    if (
        report.get("schema") != "weatheredit_court_layer_result_v1"
        or [(row["id"], row["file"]) for row in report["views"]] != expected
        or not 0 <= report["peak_sampled_gpu_mib"] <= MAX_GPU_MIB
    ):
        raise ValueError("WeatherEdit render receipt disagrees with its layer request.")
    return report


def compose_jpeg(
    jpeg: bytes, layer: Path, output: Path
) -> tuple[np.ndarray, np.ndarray]:
    a0 = decode_jpeg(jpeg, IMAGE_SIZE)
    background = a0.astype(np.float32) / 255
    with np.load(layer, allow_pickle=False) as archive:
        transmittance = archive["transmittance"]
        rgb = composite_weather(
            background,
            archive["premultiplied_linear_rgb"],
            transmittance,
            background_space=ColorSpace.SRGB,
            working_space=ColorSpace.LINEAR_SRGB,
            output_space=ColorSpace.SRGB,
        )
    raster = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    if np.array_equal(raster, a0):
        raise ValueError(f"Weather layer has no visible contribution: {layer.stem}")
    Image.fromarray(raster).save(output, format="JPEG", quality=95, subsampling=0)
    return transmittance, rgb


def _read_pin(pin: dict[str, str], root: Path | None = None) -> Path:
    path = (
        Path(pin["path"]).resolve(strict=True)
        if root is None
        else contained(root, pin["path"])
    )
    if file_sha256(path) != pin["sha256"]:
        raise ValueError(f"Pinned artifact changed: {path}")
    return path


def read_shared_proxy(
    path: Path, views: FrozenViews, scene: dict[str, Any]
) -> dict[str, Any]:
    proxy: dict[str, Any] = read_json(path)
    if (
        proxy.get("schema") != "court_weather_sun_proxy_v1"
        or proxy.get("view_manifest_sha256") != views.sha
        or proxy.get("kind") != "verified_static_geometry"
        or proxy.get("depth_space") != "nht_camera_z"
        or proxy.get("definition") != PROXY_DEFINITION
        or proxy.get("miss_policy") != PROXY_MISS_POLICY
        or (proxy.get("near_z"), proxy.get("far_z"))
        != (scene["near_z"], scene["far_z"])
        or proxy.get("nht_scene_units_per_metre") != scene["nht_scene_units_per_metre"]
        or proxy.get("class_codes") != {"hit": HIT, "sky": SKY, "unknown": UNKNOWN}
        or proxy.get("mesh_sha256") != proxy.get("geometry", {}).get("sha256")
    ):
        raise ValueError(
            "W1 requires the frozen W1/W2 camera-Z proxy without net occlusion."
        )
    _read_pin(proxy["geometry"], path.parent)
    return proxy


def read_proxy_depth(
    path: Path, proxy: dict[str, Any], key: str, size: tuple[int, int]
) -> tuple[Path, np.ndarray]:
    if key not in proxy["views"]:
        raise ValueError(f"Shared proxy has no depth for frozen view {key}.")
    record = proxy["views"][key]
    depth_path = _read_pin(record, path.parent)
    class_path = _read_pin(record["classes"], path.parent)
    depth = np.load(depth_path, allow_pickle=False)
    classes = np.load(class_path, allow_pickle=False)
    hits = classes == HIT
    if (
        depth.shape != size[::-1]
        or classes.shape != depth.shape
        or depth.dtype != np.float32
        or classes.dtype != np.uint8
        or (classes > SKY).any()
        or not np.all((depth[hits] >= proxy["near_z"]) & (depth[hits] < proxy["far_z"]))
        or not np.isposinf(depth[~hits]).all()
    ):
        raise ValueError(f"Shared proxy hit and miss depths are invalid for {key}.")
    return depth_path, depth


def weatheredit_head(vendor_root: Path) -> str:
    fork = vendor_root / "WeatherEdit"
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(fork),
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "General_Scene",
        ],
        text=True,
    )
    if dirty:
        raise ValueError("WeatherEdit General_Scene contains pending changes.")
    return subprocess.check_output(
        ["git", "-C", str(fork), "rev-parse", "HEAD"], text=True
    ).strip()


def verified_weatheredit_build(vendor_root: Path) -> dict[str, Any]:
    path = vendor_root / "build.json"
    build = read_json(path)
    if build.get("schema") != "court_weather_sun_weatheredit_build_v1" or build.get(
        "weatheredit_commit"
    ) != weatheredit_head(vendor_root):
        raise ValueError("WeatherEdit build metadata differs from the checkout.")
    for key in ("lock", "wheel", "extension", "weather_config"):
        _read_pin(build[key], vendor_root)
    return {**build, "build_sha256": file_sha256(path)}


def render_shard(request_path: Path) -> None:
    """Vendor command for the shared shard runner, using approved B00 assets."""
    request = read_json(request_path)
    if (
        request.get("schema") != "court_weather_sun_shard_request_v1"
        or request.get("condition") != "W1"
    ):
        raise ValueError("Expected a W1 generation shard request.")
    settings = read_json(_read_pin(request["settings"]))
    if (
        settings.get("schema") != "court_weather_sun_weatheredit_settings_v1"
        or settings.get("strength_status") != "frozen"
    ):
        raise ValueError("W1 production requires the jointly frozen strengths.")
    views = FrozenViews.read(Path(settings["inputs"]), MANIFEST_SHA)
    if (
        request["view_manifest_sha256"] != views.sha
        or request["checkpoint"]["sha256"]
        != views.document["scene"]["checkpoint"]["sha256"]
    ):
        raise ValueError(
            "W1 must use the frozen views and the original NHT checkpoint."
        )
    scene = scene_geometry(views, Path(settings["scene_root"]))
    proxy_manifest_path = _read_pin(settings["proxy_manifest"])
    proxy = read_shared_proxy(proxy_manifest_path, views, scene)
    vendor_root = Path(settings["vendor_root"]).resolve(strict=True)
    build = verified_weatheredit_build(vendor_root)
    if (
        build["weatheredit_commit"] != settings["weatheredit_commit"]
        or build["build_sha256"] != settings["weatheredit_build_sha256"]
    ):
        raise ValueError("WeatherEdit checkout differs from the frozen settings.")
    approved = {
        row["base_sample_id"]: row
        for row in views.rows("train")
        if row["edit"] is not None
    }
    output = Path(request["output_directory"])
    rows = []
    jpegs = {}
    for sample in request["samples"]:
        key = sample["base_sample_id"]
        row = approved[key]
        depth_path, _ = read_proxy_depth(proxy_manifest_path, proxy, key, IMAGE_SIZE)
        view = vendor_view(row, scene, depth_path)
        weather = row["edit"]["weather"]
        if (
            sample["K"] != view["K"]
            or sample["camera_to_nht_scene"] != view["camera_to_scene"]
            or sample["weather"] != weather
            or (sample["width"], sample["height"]) != IMAGE_SIZE
            or sample["a0_jpeg_sha256"] != row["a0_jpeg"]["sha256"]
        ):
            raise ValueError(f"Shard row disagrees with the frozen view: {key}")
        recipe = checked_recipe(
            settings["recipes"][weather["kind"]][weather["strength"]]
        )
        rows.append({**view, "weather": weather, "recipe": recipe})
        jpegs[key], _ = views.a0(row)
    if not rows or len(jpegs) != len(rows):
        raise ValueError("Expected nonempty and unique W1 shard IDs.")
    with TemporaryDirectory(dir=output.parent, prefix=".w1-") as temporary:
        work = Path(temporary) / "weatheredit"
        report = render_layers(vendor_root, work, scene["vendor_scene"], rows)
        for key, jpeg in jpegs.items():
            compose_jpeg(
                jpeg, work / "layers" / (key + ".npz"), output / (key + ".jpg")
            )
    save_json_atomic(
        {
            "schema": "court_weather_sun_shard_result_v1",
            "peak_vram_mib": report["peak_sampled_gpu_mib"],
            "weatheredit": report,
        },
        Path(request["result_path"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    try:
        render_shard(args.request)
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            error.returncode if error.returncode > 0 else 128 - error.returncode
        ) from error


if __name__ == "__main__":
    main()
