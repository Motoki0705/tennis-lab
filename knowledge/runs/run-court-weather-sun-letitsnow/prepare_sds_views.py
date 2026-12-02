"""Prepare fixed NHT RGB and mesh camera-Z for captured training views."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from frozen_views import FrozenViews
from prepare_inputs import (
    SCENE_SHA,
    VIEW_SHA,
    captured_train_images,
    letterbox_K,
    read_pin,
)

from src.synthetic_data_generation.dataset.court.assets import file_sha256
from src.synthetic_data_generation.rendering.nht.client import NHTRenderClient
from src.synthetic_data_generation.rendering.nht.contracts import (
    NHT_RENDER_COMMAND,
    NHTRenderCamera,
    NHTRenderCommandRequest,
    NHTRenderRequest,
)
from src.synthetic_data_generation.scene_contract import RigidTransform


def render_executable(value: str) -> str | Path:
    return value if value == NHT_RENDER_COMMAND else Path(value)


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
    if len(selected) != len(train):
        raise ValueError("NHT observed cameras and pinned train split disagree")
    if args.smoke_views is not None:
        if not 1 <= args.smoke_views <= len(selected):
            raise ValueError("Invalid diagnostic capture count")
        indices = np.linspace(0, len(selected) - 1, args.smoke_views, dtype=int)
        selected = [selected[i] for i in indices]
    width, height = (352, 240) if args.small_fixture else (720, 480)
    if not 0 < args.near < args.far:
        raise ValueError("Invalid shared clip interval")
    root = args.output.resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(root)
    with TemporaryDirectory(dir=root.parent, prefix=".w2-sds-") as temporary:
        staging = Path(temporary) / "stage"
        (staging / "rgb").mkdir(parents=True)
        views, requests = [], []
        for camera in selected:
            native = np.asarray(camera.intrinsics).reshape(3, 3)
            K, support = letterbox_K(
                native, (camera.width, camera.height), (width, height)
            )
            left, top, right, bottom = support
            cropped = K.copy()
            cropped[0, 2] -= left
            cropped[1, 2] -= top
            requests.append(
                NHTRenderCamera(
                    camera.camera_id,
                    right - left,
                    bottom - top,
                    tuple(cropped.ravel()),
                    camera.camera_to_scene,
                )
            )
            views.append(
                {
                    "id": camera.camera_id,
                    "width": width,
                    "height": height,
                    "K": K.ravel().tolist(),
                    "camera_to_nht_scene": camera.camera_to_scene.to_list(),
                    "support": list(support),
                    "near": args.near,
                    "far": args.far,
                    "files": {},
                }
            )
        manifest = {
            "schema": "fixed_weather_views_v1",
            "views": views,
            "scene_manifest_sha256": SCENE_SHA,
            "mesh_sha256": args.mesh_sha256,
            "diagnostic_capture_count": args.smoke_views,
        }
        output_manifest = staging / "views.json"
        output_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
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
        sds_by_id = {view["id"]: view for view in views}
        qa_dir = staging / "qa-reference"
        qa_rows = []
        if args.qa_views is not None:
            qa_dir.mkdir()
            frozen = FrozenViews.read(args.qa_views, VIEW_SHA)
            for row in frozen.calibration():
                key = row["base_sample_id"]
                if key in sds_by_id:
                    raise ValueError("Calibration and SDS capture request IDs overlap")
                camera = row["camera"]
                requests.append(
                    NHTRenderCamera(
                        key,
                        camera["width"],
                        camera["height"],
                        tuple(camera["intrinsics"]),
                        RigidTransform.from_matrix(
                            np.asarray(row["camera_to_nht_scene"]).reshape(4, 4)
                        ),
                    )
                )
        for i in range(0, len(requests), 16):
            with TemporaryDirectory(dir=staging, prefix=".nht-") as batch:
                batch_root = Path(batch)
                result = client.render(
                    NHTRenderCommandRequest(
                        scene_path,
                        batch_root / "result",
                        arbitrary_cameras=NHTRenderRequest(tuple(requests[i : i + 16])),
                        arbitrary_request_path=batch_root / "request.json",
                        executable=args.nht_executable,
                        batch_size=4,
                        without_source_images=True,
                    )
                )
                for camera, record in zip(
                    requests[i : i + 16], result.records, strict=True
                ):
                    if camera.camera_id != record.camera_id:
                        raise ValueError("NHT changed request order")
                    arrays = record.load_arrays()
                    if camera.camera_id not in sds_by_id:
                        path = qa_dir / f"{camera.camera_id}.npz"
                        np.savez(
                            path, depth=arrays.depth[..., 0], alpha=arrays.alpha[..., 0]
                        )
                        qa_rows.append(
                            {
                                "id": camera.camera_id,
                                "path": path.name,
                                "sha256": file_sha256(path),
                            }
                        )
                        continue
                    view = sds_by_id[camera.camera_id]
                    left, top, right, bottom = view["support"]
                    rgb = np.zeros((height, width, 3), dtype=np.float32)
                    rgb[top:bottom, left:right] = np.clip(arrays.rgb, 0, 1)
                    rgb_file = staging / "rgb" / f"{record.camera_id}.npy"
                    proxy_file = staging / "proxy" / f"{record.camera_id}.npy"
                    np.save(rgb_file, rgb, allow_pickle=False)
                    for name, path in (("rgb", rgb_file), ("proxy_z", proxy_file)):
                        view["files"][name] = {
                            "path": str(path.relative_to(staging)),
                            "sha256": file_sha256(path),
                        }
        if args.qa_views is not None:
            (qa_dir / "manifest.json").write_text(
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
        staging.rename(root)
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
    args = p.parse_args()
    if args.qa_anchors is not None and args.qa_views is None:
        p.error("--qa-anchors needs --qa-views")
    prepare(args)


if __name__ == "__main__":
    main()
