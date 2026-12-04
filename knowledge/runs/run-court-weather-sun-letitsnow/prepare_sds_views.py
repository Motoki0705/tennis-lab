"""Prepare fixed NHT RGB and mesh camera-Z for captured training views."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

import numpy as np
from adapter import scene_geometry
from frozen_views import FrozenViews
from mesh_qa import read_qa_anchors
from prepare_inputs import (
    SCENE_SHA,
    VIEW_SHA,
    captured_train_images,
    letterbox_K,
    read_pin,
)
from qa_metrics import _read_masks
from verify_sds_inputs import CACHE_SCHEMA

from src.synthetic_data_generation.dataset.court.assets import file_sha256
from src.synthetic_data_generation.rendering.nht.client import NHTRenderClient
from src.synthetic_data_generation.rendering.nht.contracts import (
    NHT_RENDER_COMMAND,
    NHTRenderCamera,
    NHTRenderCommandRequest,
    NHTRenderRequest,
)
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera


def render_executable(value: str) -> str | Path:
    return value if value == NHT_RENDER_COMMAND else Path(value)


def capture_view(
    camera: SceneCamera, width: int, height: int, near: float, far: float
) -> tuple[NHTRenderCamera, dict[str, Any]]:
    K, support = letterbox_K(
        np.asarray(camera.intrinsics).reshape(3, 3),
        (camera.width, camera.height),
        (width, height),
    )
    left, top, right, bottom = support
    cropped = K.copy()
    cropped[0, 2] -= left
    cropped[1, 2] -= top
    # The public client derives observed provenance from the scene's ID inventory.
    request = NHTRenderCamera(
        f"w2-sds-{camera.camera_id}",
        right - left,
        bottom - top,
        tuple(cropped.ravel()),
        camera.camera_to_scene,
    )
    return request, {
        "id": camera.camera_id,
        "nht_camera_id": request.camera_id,
        "width": width,
        "height": height,
        "K": K.ravel().tolist(),
        "camera_to_nht_scene": camera.camera_to_scene.to_list(),
        "support": list(support),
        "near": near,
        "far": far,
        "files": {},
    }


def validate_render_ids(
    requests: list[NHTRenderCamera], observed: tuple[SceneCamera, ...]
) -> None:
    render_ids = set(camera.camera_id for camera in requests)
    if len(render_ids) != len(requests):
        raise ValueError("Duplicate arbitrary NHT camera IDs")
    collisions = render_ids.intersection(camera.camera_id for camera in observed)
    if collisions:
        raise ValueError(
            f"Arbitrary NHT IDs collide with observed IDs: {sorted(collisions)}"
        )


def reusable_rgb_files(
    cache: Path, receipt_sha: str, views: list[dict[str, Any]]
) -> dict[str, tuple[Path, str]]:
    receipt = json.loads(read_pin(cache / "receipt.json", receipt_sha).read_text())
    manifest = json.loads(
        read_pin(cache / "views.json", receipt["views_sha256"]).read_text()
    )
    if (
        receipt["schema"] != CACHE_SCHEMA
        or manifest["schema"] != "fixed_weather_views_v1"
        or manifest["scene_manifest_sha256"] != SCENE_SHA
        or len(manifest["views"]) != receipt["capture_view_count"]
    ):
        raise ValueError("Expected a pinned RGB cache for the frozen B00 captures")
    current = {view["id"]: view for view in views}
    reused: dict[str, tuple[Path, str]] = {}
    for view in manifest["views"]:
        view_id = view["id"]
        target = current.get(view_id)
        if (
            target is None
            or view_id in reused
            or any(
                view.get(key) != value
                for key, value in target.items()
                if key != "files"
            )
        ):
            raise ValueError(f"Mismatched reuse camera {view_id}")
        pin = view["files"]["rgb"]
        path = read_pin(cache / pin["path"], pin["sha256"])
        rgb = np.load(path, mmap_mode="r", allow_pickle=False)
        if rgb.shape != (view["height"], view["width"], 3) or rgb.dtype != np.float32:
            raise ValueError(f"Mismatched reuse RGB raster for {view_id}")
        reused[view_id] = (path, pin["sha256"])
    return reused


def prepare(args: argparse.Namespace) -> None:
    scene_doc = json.loads(
        read_pin(args.scene_export / "scene-manifest.json", SCENE_SHA).read_text()
    )
    train = captured_train_images(args.scene_export, scene_doc["files"])
    scene_path = args.nht_scene.resolve(strict=True)
    pinned = {
        Path(row["path"]).name: row["sha256"]
        for row in scene_doc["inputs"]["scene_files"]
        if row["path"].startswith("reconstruction/export/")
    }
    for name in (
        "scene.json",
        "cameras.json",
        "runtime-config.json",
        "ckpt_29999_rank0.pt",
    ):
        paths = {
            "runtime-config.json": "model/runtime-config.json",
            "ckpt_29999_rank0.pt": "model/ckpts/ckpt_29999_rank0.pt",
        }
        read_pin(scene_path.parent / paths.get(name, name), pinned[name])
    mesh = read_pin(args.mesh, args.mesh_sha256)
    client = NHTRenderClient()
    observed = client.validate_scene(scene_path, without_source_images=True).cameras
    selected = [camera for camera in observed if Path(camera.image_path).name in train]
    if len(selected) != len(train) or {
        Path(c.image_path).name for c in selected
    } != set(train):
        raise ValueError("NHT observed cameras and pinned train split disagree")
    if args.smoke_views is not None:
        if not 1 <= args.smoke_views <= len(selected):
            raise ValueError("Invalid diagnostic capture count")
        indices = np.linspace(0, len(selected) - 1, args.smoke_views, dtype=int)
        selected = [selected[i] for i in indices]
    width, height = (352, 240) if args.small_fixture else (720, 480)
    if not 0 < args.near < args.far or not math.isfinite(args.far):
        raise ValueError("Invalid shared clip interval")
    if (
        not os.access(args.vendor_python, os.X_OK)
        or not Path(args.vendor_python).is_file()
    ):
        raise FileNotFoundError(args.vendor_python)
    requests, views = [], []
    for camera in selected:
        request, view = capture_view(camera, width, height, args.near, args.far)
        requests.append(request)
        views.append(view)
    sds_by_id = {view["nht_camera_id"]: view for view in views}
    reused = (
        reusable_rgb_files(args.reuse_rgb_cache, args.reuse_rgb_receipt_sha256, views)
        if args.reuse_rgb_cache is not None
        else {}
    )
    requests = [
        request
        for request in requests
        if sds_by_id[request.camera_id]["id"] not in reused
    ]
    if args.qa_views is not None:
        frozen = FrozenViews.read(args.qa_views, VIEW_SHA)
        calibration = frozen.calibration()
        geometry = scene_geometry(frozen, scene_path.parents[2])
        if (args.near, args.far) != (geometry["near_z"], geometry["far_z"]):
            raise ValueError("Diagnostic clips must match the frozen scene")
        if args.qa_anchors is not None:
            ids = [row["base_sample_id"] for row in calibration]
            anchors = read_qa_anchors(args.qa_anchors, ids)
            if args.validate_only:
                for anchor in anchors:
                    _read_masks(args.qa_anchors.parent, anchor)
        for row in calibration:
            camera = row["camera"]
            requests.append(
                NHTRenderCamera(
                    row["base_sample_id"],
                    camera["width"],
                    camera["height"],
                    tuple(camera["intrinsics"]),
                    RigidTransform.from_matrix(
                        np.asarray(row["camera_to_nht_scene"]).reshape(4, 4)
                    ),
                )
            )
    validate_render_ids(requests, observed)
    manifest = {
        "schema": "fixed_weather_views_v1",
        "views": views,
        "scene_manifest_sha256": SCENE_SHA,
        "mesh_sha256": args.mesh_sha256,
        "diagnostic_capture_count": args.smoke_views,
    }
    if reused:
        manifest["reused_rgb_receipt_sha256"] = args.reuse_rgb_receipt_sha256
        manifest["reused_rgb_capture_ids"] = sorted(reused)
    root = args.output.resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(root)
    with TemporaryDirectory(dir=root.parent, prefix=".w2-sds-") as temporary:
        staging = Path(temporary) / "stage"
        batches = []
        for i in range(0, len(requests), 16):
            batch_root = Path(temporary) / f"nht-{i // 16}"
            command = NHTRenderCommandRequest(
                scene_path,
                batch_root / "result",
                arbitrary_cameras=NHTRenderRequest(tuple(requests[i : i + 16])),
                arbitrary_request_path=batch_root / "request.json",
                executable=args.nht_executable,
                batch_size=4,
                without_source_images=True,
            )
            batches.append(command)
        if args.validate_only:
            print(
                json.dumps(
                    {
                        "event": "b00_nht_preflight",
                        "capture_ids": [view["id"] for view in views],
                        "capture_render_ids": list(sds_by_id),
                        "reused_rgb_capture_count": len(reused),
                        "new_capture_count": len(views) - len(reused),
                        "calibration_view_count": len(requests)
                        - len(views)
                        + len(reused),
                        "nht_argv": [command.argv() for command in batches],
                    }
                )
            )
            return
        (staging / "rgb").mkdir(parents=True)
        output_manifest = staging / "views.json"
        output_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        proxy_start = monotonic()
        subprocess.run(
            [
                str(args.vendor_python.absolute()),
                str(Path(__file__).with_name("proxy_z.py").resolve()),
                "--mesh",
                str(mesh),
                "--views",
                str(output_manifest),
                "--output",
                str(staging / "proxy"),
            ],
            check=True,
        )
        print(
            json.dumps(
                {
                    "event": "capture_proxy_timing",
                    "captures": len(views),
                    "seconds": monotonic() - proxy_start,
                }
            ),
            flush=True,
        )
        for view in views:
            view_id = view["id"]
            proxy_file = staging / "proxy" / f"{view_id}.npy"
            view["files"]["proxy_z"] = {
                "path": str(proxy_file.relative_to(staging)),
                "sha256": file_sha256(proxy_file),
            }
            if view_id in reused:
                source, digest = reused[view_id]
                output = staging / "rgb" / f"{view_id}.npy"
                shutil.copyfile(source, output)
                read_pin(output, digest)
                view["files"]["rgb"] = {
                    "path": str(output.relative_to(staging)),
                    "sha256": digest,
                }
        qa_dir = staging / "qa-reference"
        qa_rows = []
        if args.qa_views is not None:
            qa_dir.mkdir()
        for command in batches:
            started = monotonic()
            for record in client.render(command).records:
                arrays = record.load_arrays()
                view = sds_by_id.get(record.camera_id)
                if view is None:
                    path = qa_dir / f"{record.camera_id}.npz"
                    np.savez(
                        path, depth=arrays.depth[..., 0], alpha=arrays.alpha[..., 0]
                    )
                    qa_rows.append(
                        {
                            "id": record.camera_id,
                            "path": path.name,
                            "sha256": file_sha256(path),
                        }
                    )
                    continue
                left, top, right, bottom = view["support"]
                rgb = np.zeros((height, width, 3), dtype=np.float32)
                rgb[top:bottom, left:right] = np.clip(arrays.rgb, 0, 1)
                rgb_file = staging / "rgb" / f"{view['id']}.npy"
                np.save(rgb_file, rgb, allow_pickle=False)
                view["files"]["rgb"] = {
                    "path": str(rgb_file.relative_to(staging)),
                    "sha256": file_sha256(rgb_file),
                }
            shutil.rmtree(command.output_directory.parent)
            print(
                json.dumps(
                    {
                        "event": "capture_batch_timing",
                        "captures": sum(
                            key in sds_by_id for key in command.expected_camera_ids
                        ),
                        "seen_views": len(command.expected_camera_ids),
                        "seconds": monotonic() - started,
                    }
                ),
                flush=True,
            )
        qa_manifest = qa_dir / "manifest.json"
        if any(view["files"].keys() != {"rgb", "proxy_z"} for view in views):
            raise ValueError("The B00 cache is missing RGB or proxy data")
        if args.qa_views is not None:
            qa_manifest.write_text(
                json.dumps(
                    {
                        "schema": "w2_mesh_qa_nht_expected_z_v1",
                        "view_manifest_sha256": VIEW_SHA,
                        "scene_manifest_sha256": SCENE_SHA,
                        "near": args.near,
                        "far": args.far,
                        "rows": qa_rows,
                    },
                    indent=2,
                )
                + "\n"
            )
        output_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        receipt = {
            "schema": CACHE_SCHEMA,
            "views_sha256": file_sha256(output_manifest),
            "qa_reference_sha256": file_sha256(qa_manifest)
            if qa_manifest.is_file()
            else None,
            "capture_view_count": len(views),
            "calibration_view_count": len(qa_rows),
        }
        receipt_path = staging / "receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        receipt_sha256 = file_sha256(receipt_path)
        staging.rename(root)
        print(
            json.dumps(
                {
                    "event": "b00_nht_cache_published",
                    "receipt_sha256": receipt_sha256,
                    **receipt,
                }
            ),
            flush=True,
        )
    if args.qa_anchors is not None:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("mesh_qa.py")),
                "--inputs",
                str(args.qa_views),
                "--scene-root",
                str(scene_path.parents[2]),
                "--mesh",
                str(mesh),
                "--mesh-sha256",
                args.mesh_sha256,
                "--anchors",
                str(args.qa_anchors),
                "--references",
                str(root / "qa-reference"),
                "--vendor-python",
                str(args.vendor_python),
                "--output",
                str(root / "mesh-qa.json"),
            ],
            check=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene-export", "nht-scene", "mesh", "vendor-python", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--mesh-sha256", required=True)
    p.add_argument("--nht-executable", required=True, type=render_executable)
    p.add_argument("--near", type=float, required=True)
    p.add_argument("--far", type=float, required=True)
    p.add_argument("--small-fixture", action="store_true")
    p.add_argument("--smoke-views", type=int)
    p.add_argument("--qa-views", type=Path)
    p.add_argument("--qa-anchors", type=Path)
    p.add_argument("--reuse-rgb-cache", type=Path)
    p.add_argument("--reuse-rgb-receipt-sha256")
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    if args.qa_anchors is not None and args.qa_views is None:
        p.error("--qa-anchors needs --qa-views")
    if (args.reuse_rgb_cache is None) != (args.reuse_rgb_receipt_sha256 is None):
        p.error("RGB reuse needs both the cache directory and receipt SHA-256")
    prepare(args)


if __name__ == "__main__":
    main()
