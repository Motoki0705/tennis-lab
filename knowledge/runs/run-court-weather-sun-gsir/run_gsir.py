"""Validate and launch a pinned S1 stage, and publish its shared-display artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import cv2
import numpy as np

RUN_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(RUN_DIR.parents[2]), str(RUN_DIR.parent / "run-court-weather-sun-scene")]
from lighting import encode_linear_jpeg  # noqa: E402

NATIVE_EXTENSION_PATHS = (
    "gs-ir/",
    "pbr/renderutils/",
    "submodules/diff-gaussian-rasterization/",
    "submodules/simple-knn/",
)


def vendor_environment(vendor: Path, inherited: Mapping[str, str]) -> dict[str, str]:
    """Keep the queue GPU selection and expose the WSL driver utilities."""

    driver = "/usr/lib/wsl/lib"
    env = dict(inherited)
    env.pop("PYTHONPATH", None)
    env["PATH"] = os.pathsep.join((driver, inherited.get("PATH") or os.defpath))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (driver, inherited.get("LD_LIBRARY_PATH"))))
    env["GSIR_REQUIRE_COMPILED_PBR"] = "1"
    env["TORCH_EXTENSIONS_DIR"] = str(vendor / "torch_extensions")
    return env


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_file(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def read_json(path: Path, schema: str) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_bytes())
    if value.get("schema") != schema:
        raise ValueError(f"{path}: expected {schema}")
    return value


def write_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def check_bundle(
    scene: Path, scene_hash: str, lighting: Path, lighting_hash: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    scene_manifest = scene / "scene-manifest.json"
    light_manifest = lighting / "lighting-manifest.json"
    check_file(scene_manifest, scene_hash)
    check_file(light_manifest, lighting_hash)
    scene_input = read_json(scene_manifest, "court_weather_sun_scene_v1")
    light_input = read_json(light_manifest, "court_weather_sun_lighting_v1")
    if scene_input["inputs"]["view_manifest"]["sha256"] != light_input["view_manifest"]["sha256"]:
        raise ValueError("Scene and light bundles refer to different frozen view assignments")
    return scene_input, light_input


def check_request(request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    config = request["config"]
    scene = Path(config["scene"])
    lighting = Path(config["light_root"])
    scene_input, light_input = check_bundle(
        scene, config["scene_sha256"], lighting, config["lighting_sha256"]
    )
    if config["mode"] == "fixture":
        if request["stage"] != "fixture":
            raise ValueError("Fixture stages are launched as a single independent job")
        for row in request["views"]:
            name = f"lights/{row['light_id']}.json"
            check_file(lighting / name, light_input["files"][name])
        return scene_input, light_input
    if config["scene_units_per_metre"] != scene_input["nht_scene_units_per_metre"]:
        raise ValueError("Scene scale differs from the pinned receipt")
    stage = request["stage"]
    if stage in ("geometry", "material"):
        for name, sha in scene_input["files"].items():
            if name == "captured-splits.json" or name.startswith(("sparse/0/", "images/")):
                check_file(scene / name, sha)
    if stage == "relight" and request.get("material", {}).get("stage") != "material":
        raise ValueError("Relighting requires a material checkpoint reference with stage=material")
    if stage in ("relight", "shadow_probe"):
        split = request["split"]
        camera_file = f"cameras/{split}.json"
        check_file(scene / camera_file, scene_input["files"][camera_file])
        assignments = {row["base_sample_id"]: row["light_id"] for row in light_input["assignments"][split]}
        pairs = [(row["base_sample_id"], row["light_id"]) for row in request["views"]]
        if (
            not pairs
            or len(set(pairs)) != len(pairs)
            or any(assignments.get(key) != light for key, light in pairs)
        ):
            raise ValueError("A relighting request changed the frozen assignments")
        if Path(request["lights"]) != lighting / "lights":
            raise ValueError("Relighting must read the pinned light bundle")
        for light in {light for _, light in pairs}:
            name = f"lights/{light}.json"
            check_file(lighting / name, light_input["files"][name])
        shadow = request.get("shadow", {})
        plan = shadow.get("receiver_plan")
        if plan is None and (stage == "shadow_probe" or config["mode"] in ("benchmark", "production")):
            raise ValueError("A frozen ground footprint is required")
        if plan is not None:
            plan_path = Path(plan["path"])
            check_file(plan_path, plan["sha256"])
            footprint = read_json(plan_path, "tennis_s1_shadow_receivers_v1")
            if (
                footprint["scene_sha256"] != config["scene_sha256"]
                or footprint["view_manifest_sha256"] != scene_input["inputs"]["view_manifest"]["sha256"]
                or footprint["calibration_cameras_sha256"] != scene_input["files"]["cameras/calibration.json"]
                or footprint["sparse_ground_sha256"] != scene_input["files"]["sparse/0/points3D.txt"]
            ):
                raise ValueError("Ground footprint belongs to a different frozen scene")
            if (stage == "shadow_probe" or config["mode"] == "production") and "weather_box" not in footprint:
                raise ValueError("The receiver footprint must declare the shared weather box")
    return scene_input, light_input


def verify_checkout(path: Path, expected: str) -> None:
    head = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", path, "status", "--porcelain"], text=True)
    if head != expected or status:
        raise ValueError(f"Unexpected or modified vendor checkout {path}")


def check_native_sources(checkout: Path, build_commit: str, runtime_commit: str) -> None:
    result = subprocess.run(
        ["git", "-C", checkout, "diff", "--quiet", "--no-ext-diff", build_commit, runtime_commit, "--",
         *NATIVE_EXTENSION_PATHS],
        check=False,
    )
    if result.returncode:
        raise ValueError("Native extension sources differ from the wheel build commit")


def verify_runtime(vendor: Path, expected: dict[str, Any]) -> tuple[Path, Path, Path]:
    checkout = vendor / "GS-IR"
    nvdiffrast = vendor / "nvdiffrast"
    source = expected["build"]["source_commit"]
    runtime = expected["gsir"]["commit"]
    nvd_commit = expected["nvdiffrast"]["commit"]
    verify_checkout(checkout, runtime)
    verify_checkout(nvdiffrast, nvd_commit)
    check_native_sources(checkout, source, runtime)
    env = vendor / "environment"
    check_file(env / "uv.lock", expected["build"]["uv_lock_sha256"])
    wheel_dir = vendor / "wheels" / source
    build_receipt = wheel_dir / "build-receipt.txt"
    check_file(build_receipt, expected["build"]["receipt_sha256"])
    if build_receipt.read_text().splitlines()[:2] != [source, nvd_commit]:
        raise ValueError("Wheel receipt does not identify the pinned sources")
    for name, sha in expected["build"]["wheels"].items():
        check_file(wheel_dir / name, sha)
    return checkout, nvdiffrast, env / ".venv/bin/python"


def verify_shadow_checkout(vendor: Path, pins: dict[str, Any]) -> tuple[Path, Path]:
    checkout = vendor / "GS-IR-observation"
    verify_checkout(checkout, pins["fork_commit"])
    check_native_sources(checkout, pins["native_build_commit"], pins["fork_commit"])
    build = vendor / "observation-wheels" / pins["native_build_commit"]
    binary, = (build / "site/diff_gaussian_rasterization").glob("_C*.so")
    wheel, = build.glob("*.whl")
    check_file(build / "build-receipt.txt", pins["receipt_sha256"])
    check_file(binary, pins["binary_sha256"])
    check_file(wheel, pins["wheel_sha256"])
    check_file(vendor / "environment/uv.lock", pins["uv_lock_sha256"])
    return checkout, build / "site"


def check_benchmark_extension(
    request: dict[str, Any], checkout: Path, runtime: dict[str, Any]
) -> None:
    extension = request.get("extend_resume")
    if extension is None:
        return
    previous_request = Path(extension["request"]["path"])
    previous_runtime = Path(extension["runtime"]["path"])
    check_file(previous_request, extension["request"]["sha256"])
    check_file(previous_runtime, extension["runtime"]["sha256"])
    prior = read_json(previous_request, "tennis_s1_request_v1")
    pin = read_json(previous_runtime, "tennis_s1_runtime_v1")
    if (
        prior["stage"] != "geometry"
        or prior["config"]["mode"] != "benchmark"
        or prior["output"] != request["resume"]["path"]
        or prior["config"]["runtime_lock_sha256"] != extension["runtime"]["sha256"]
        or pin["build"] != runtime["build"]
        or pin["nvdiffrast"] != runtime["nvdiffrast"]
        or {k: v for k, v in pin["gsir"].items() if k != "commit"}
        != {k: v for k, v in runtime["gsir"].items() if k != "commit"}
    ):
        raise ValueError("Benchmark extension must preserve the build and start from the pinned prior geometry")
    subprocess.run(
        ["git", "-C", checkout, "merge-base", "--is-ancestor", pin["gsir"]["commit"], runtime["gsir"]["commit"]],
        check=True,
    )


def publish_images(
    directory: Path,
    pairs: list[dict[str, Any]],
    light_receipt: dict[str, Any],
    output: Path,
) -> dict[str, str]:
    """Publish one JPEG per validated render plus the NPZ source hash."""

    expected = {f"{row['base_sample_id']}--{row['light_id']}" for row in pairs}
    if len(expected) != len(pairs) or {p.stem for p in directory.glob("*.npz")} != expected:
        raise ValueError("The rendered sample IDs do not match the requested set")
    exposure = light_receipt["exposure"]
    hashes = {}
    for key in sorted(expected):
        arrays = directory / f"{key}.npz"
        hashes[f"render/{arrays.name}"] = sha256(arrays)
        with np.load(arrays, allow_pickle=False) as data:
            linear = data["linear"]
            if linear.dtype != np.float32 or linear.ndim != 3 or linear.shape[-1] != 3 or not np.isfinite(linear).all():
                raise ValueError(f"{key}: expected finite float32 linear RGB")
            jpeg = output / f"{key}.jpg"
            write_once(jpeg, encode_linear_jpeg(linear, exposure))
            hashes[jpeg.name] = sha256(jpeg)
            if "no_edit_sh_srgb" in data:
                sh_srgb = np.rint(np.clip(data["no_edit_sh_srgb"], 0, 1) * 255).astype(np.uint8)
                ok, encoded = cv2.imencode(".jpg", sh_srgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError(f"{key}: could not encode SH control")
                write_once(output / f"{key}--no-edit-sh.jpg", encoded.tobytes())
                hashes[f"{key}--no-edit-sh.jpg"] = sha256(output / f"{key}--no-edit-sh.jpg")
                pbr_jpeg = output / f"{key}--no-edit-pbr.jpg"
                write_once(pbr_jpeg, encode_linear_jpeg(data["no_edit_pbr"], exposure))
                hashes[pbr_jpeg.name] = sha256(pbr_jpeg)
    return hashes


def execute(args: argparse.Namespace) -> None:
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit the GPU command through the shared training queue")
    if args.metrics.exists() or args.receipt.exists():
        raise FileExistsError("Start a new immutable attempt directory")
    check_file(args.request, args.request_sha256)
    request = read_json(args.request, "tennis_s1_request_v1")
    scene_input, light_input = check_request(request)
    expected = read_json(args.pin, "tennis_s1_runtime_v1")
    vendor_pin = read_json(Path(__file__).with_name("vendor.json"), "tennis_s1_vendor_v1")
    for source in ("gsir", "nvdiffrast"):
        if expected[source] != vendor_pin[source]["identity"]:
            raise ValueError(f"Runtime pin differs from the committed {source} revision")
    checkout, _, python = verify_runtime(args.vendor, expected)
    if request["config"]["runtime_lock_sha256"] != sha256(args.pin):
        raise ValueError("The request must pin the environment and all native wheels")
    check_benchmark_extension(request, checkout, expected)
    env = vendor_environment(args.vendor, os.environ)
    stage = request["stage"]
    gsir_commit = expected["gsir"]["commit"]
    overlay = {}
    if request.get("shadow", {}).get("depth_bias_texels", 0):
        if stage != "relight" or request["config"]["mode"] != "production" or (
            request["shadow"]["depth_bias_texels"] != 2
        ):
            raise ValueError("Only the approved 2-texel production relight may use the shadow overlay")
        pins = vendor_pin["shadow_v2"]
        checkout, site = verify_shadow_checkout(args.vendor, pins)
        env["PYTHONPATH"] = str(site)
        gsir_commit = pins["fork_commit"]
        overlay = {"rasterizer_overlay_sha256": pins["wheel_sha256"]}
    script = [
        python, "-B", "-m", "tennis_s1", "--request", args.request, "--sha256",
        args.request_sha256, "--metrics", args.metrics,
    ]
    subprocess.run(script, cwd=checkout, env=env, check=True)
    output = Path(request["output"])
    hashes = {}
    if stage in ("fixture", "relight"):
        directory = output / "images" if stage == "fixture" else output
        hashes = publish_images(directory, request["views"], light_input, args.receipt.parent / "jpeg")
    files = [output] if output.is_file() else sorted(p for p in output.rglob("*") if p.is_file())
    receipt = {
        "schema": "tennis_s1_stage_receipt_v1",
        "stage": stage,
        "run_id": os.environ["TENNIS_RUN_ID"],
        "request_sha256": args.request_sha256,
        "runtime_lock_sha256": sha256(args.pin),
        "gsir_commit": gsir_commit,
        **overlay,
        "nvdiffrast_commit": expected["nvdiffrast"]["commit"],
        "view_manifest_sha256": scene_input["inputs"]["view_manifest"]["sha256"],
        "metrics_sha256": sha256(args.metrics),
        "output_files": {str(p.relative_to(output.parent)): sha256(p) for p in files},
        "jpeg_publication": hashes,
        "output_bytes": sum(p.stat().st_size for p in files),
    }
    write_once(args.receipt, (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "vendor", "pin", "metrics", "receipt"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--request-sha256", required=True)
    args = parser.parse_args()
    execute(args)


if __name__ == "__main__":
    main()
