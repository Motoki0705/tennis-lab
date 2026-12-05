"""Adapt the common shard protocol to pinned derived-W2 weather layers."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from composite import ColorSpace, composite_weather
from frozen_views import FrozenViews, decode_jpeg, sha256
from PIL import Image
from prepare_inputs import VIEW_SHA, read_pin

from src.synthetic_data_generation.dataset.court.assets import file_sha256
from src.utils.io import save_json_atomic


def file_pin(path: Path) -> dict[str, str]:
    resolved = path.resolve(strict=True)
    return {"path": str(resolved), "sha256": file_sha256(resolved)}


def resolve_pin(base: Path, pin: dict[str, str]) -> Path:
    return read_pin(base / pin["path"], pin["sha256"])


def request_samples(views: FrozenViews, role: str) -> dict[str, dict[str, Any]]:
    inventory = views.calibration() if role == "calibration" else views.rows(role)
    return {row["base_sample_id"]: row for row in inventory if row["edit"] is not None}


def calibration_samples(views: FrozenViews, effect: str | None) -> list[dict[str, Any]]:
    rows = list(request_samples(views, "calibration").values())
    if len(rows) != 32:
        raise ValueError("Expected 32 assigned calibration views")
    if effect is None:
        return rows
    selected = [row for row in rows if row["edit"]["weather"]["kind"] == effect]
    strengths = [row["edit"]["weather"]["strength"] for row in selected]
    if sorted(strengths) != ["medium"] * 8 + ["weak"] * 8:
        raise ValueError(f"Expected eight weak and eight medium {effect} QA views")
    return selected


def sample_spec(row: dict[str, Any]) -> dict[str, Any]:
    camera = row["camera"]
    return {
        "base_sample_id": row["base_sample_id"],
        "a0_jpeg_sha256": row["a0_jpeg"]["sha256"],
        "width": camera["width"],
        "height": camera["height"],
        "K": camera["intrinsics"],
        "camera_to_nht_scene": row["camera_to_nht_scene"],
        "weather": row["edit"]["weather"],
    }


def layer_view(sample: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    assignment = sample["weather"]
    kind, level = assignment["kind"], assignment["strength"]
    near, far = settings["near"], settings["far"]
    opacity = settings["opacity_strength"][kind][level]
    tick = assignment["time_tick"]
    if not (
        0 < near < far < math.inf
        and math.isfinite(opacity)
        and opacity > 0
        and type(tick) is int
        and tick >= 0
    ):
        raise ValueError("Invalid W2 clip, opacity multiplier or weather tick")
    return {
        "id": sample["base_sample_id"],
        "width": sample["width"],
        "height": sample["height"],
        "K": sample["K"],
        "camera_to_nht_scene": sample["camera_to_nht_scene"],
        "near": near,
        "far": far,
        "episode": assignment["clip_id"],
        "tick": tick,
        "opacity_strength": opacity,
        "files": {},
    }


def compose_jpeg(
    base: bytes, size: tuple[int, int], rgb: np.ndarray, t: np.ndarray
) -> bytes:
    a0 = decode_jpeg(base, size).astype(np.float32) / np.float32(255)
    if t.shape != (size[1], size[0]) or rgb.shape != (*t.shape, 3):
        raise ValueError("Weather layer dimensions disagree with A0")
    composed = composite_weather(
        a0,
        rgb,
        t,
        background_space=ColorSpace.SRGB,
        working_space=ColorSpace.LINEAR_SRGB,
        output_space=ColorSpace.SRGB,
    )
    if np.all(t == 1):
        return base
    pixels = np.round(np.clip(composed, 0, 1) * 255).astype(np.uint8)
    output = BytesIO()
    Image.fromarray(pixels).save(output, "JPEG", quality=95, subsampling=0)
    return output.getvalue()


def render_samples(
    args: argparse.Namespace,
    frozen: FrozenViews,
    rows: list[dict[str, Any]],
    paths: tuple[Path, Path],
    destination: Path,
) -> dict[str, Any]:
    settings_path, checkpoint_path = paths
    settings, checkpoints = (json.loads(path.read_text()) for path in paths)
    if (
        settings["schema"] != "court_fixed_weather_settings_v1"
        or checkpoints["schema"] != "court_fixed_weather_checkpoints_v1"
    ):
        raise ValueError("Expected pinned fixed-weather settings and checkpoints")
    if settings["view_manifest_sha256"] != frozen.sha:
        raise ValueError("W2 settings and frozen view manifest disagree")
    mesh = resolve_pin(settings_path.parent, settings["proxy_mesh"])
    samples = [sample_spec(row) for row in rows]
    manifest_rows = [layer_view(sample, settings) for sample in samples]
    strength_geometry = None
    strength_rows = []
    if args.strength_scene_root is not None:
        from adapter import scene_geometry
        from weather_strength import STRENGTH_SCHEMA, court_strength

        strength_geometry = scene_geometry(frozen, args.strength_scene_root)
    episodes: dict[str, dict[str, Any]] = {}
    for sample in samples:
        item = sample["weather"]
        key = item["clip_id"]
        pinned = settings["episodes"][key]
        if (
            pinned["particle_seed"] != item["particle_seed"]
            or pinned["effect"] != item["kind"]
        ):
            raise ValueError(f"Episode seed or kind changed for {key}")
        model = checkpoints["effects"][item["kind"]]
        tracks = (settings_path.parent / pinned["tracks"]["path"]).resolve(strict=True)
        read_pin(tracks / "manifest.json", pinned["tracks"]["sha256"])
        episodes[key] = {
            "effect": item["kind"],
            "seed": item["particle_seed"],
            "tracks": {**pinned["tracks"], "path": str(tracks)},
            "config": file_pin(resolve_pin(checkpoint_path.parent, model["config"])),
            "checkpoint": file_pin(
                resolve_pin(checkpoint_path.parent, model["checkpoint"])
            ),
        }
    manifest = {
        "schema": "fixed_weather_views_v1",
        "views": manifest_rows,
        "episodes": episodes,
    }
    python = args.vendor_python.absolute()
    script = Path(__file__).with_name("proxy_z.py").resolve()
    with TemporaryDirectory(prefix=".w2-shard-", dir=destination.parent) as temporary:
        working = Path(temporary)
        camera_path = working / "views.json"
        camera_path.write_text(json.dumps(manifest, allow_nan=False))
        proxy = working / "proxy"
        subprocess.run(
            [
                str(python),
                str(script),
                "--mesh",
                str(mesh),
                "--views",
                str(camera_path),
                "--output",
                str(proxy),
            ],
            check=True,
        )
        for view in manifest_rows:
            view["files"]["proxy_z"] = file_pin(proxy / f"{view['id']}.npy")
        camera_path.write_text(json.dumps(manifest, allow_nan=False))
        vendor = args.vendor_source.resolve(strict=True)
        rendered = working / "layers"
        subprocess.run(
            [
                str(python),
                str(Path(__file__).with_name("torch_entry.py").resolve()),
                str(vendor / "render.py"),
                "--fixed-weather",
                "--views",
                str(camera_path),
                "--output",
                str(rendered),
            ],
            cwd=vendor,
            check=True,
        )
        result = json.loads((rendered / "result.json").read_text())
        if (
            result.get("schema") != "fixed_weather_layers_v1"
            or result["input_sha256"] != file_sha256(camera_path)
            or set(result["images"]) != {row["id"] for row in manifest_rows}
        ):
            raise ValueError("Invalid W2 layer inventory")
        images = working / "images"
        images.mkdir()
        for row, view in zip(rows, manifest_rows, strict=True):
            key = view["id"]
            receipt = result["images"][key]
            if receipt["episode"] != view["episode"] or receipt["tick"] != view["tick"]:
                raise ValueError(f"Mismatched W2 layer epoch for {key}")
            jpeg, record = frozen.a0(row)
            layer = read_pin(rendered / f"{key}.npz", receipt["sha256"])
            with np.load(layer, allow_pickle=False) as output:
                image = compose_jpeg(
                    jpeg,
                    (view["width"], view["height"]),
                    output["rgb"],
                    output["transmittance"],
                )
                if strength_geometry is not None:
                    strength_rows.append(
                        {
                            "base_sample_id": key,
                            "weather": row["edit"]["weather"],
                            "jpeg_sha256": sha256(image),
                            "layer_sha256": receipt["sha256"],
                            "attenuation": court_strength(
                                output["transmittance"], view, record, strength_geometry
                            ),
                        }
                    )
            (images / f"{key}.jpg").write_bytes(image)
        # The common shard runner pre-creates an empty destination directory.
        images.replace(destination)
        if args.retain_layers:
            rendered.rename(args.retain_layers)
        if strength_geometry is not None:
            strength_path = (
                destination.parent / "w2-strength.json"
                if args.request is not None
                else destination.with_suffix(".strength.json")
            )
            save_json_atomic(
                {
                    "schema": STRENGTH_SCHEMA,
                    "view_manifest_sha256": frozen.sha,
                    "settings_sha256": file_sha256(settings_path),
                    "checkpoint_sha256": file_sha256(checkpoint_path),
                    "views": strength_rows,
                },
                strength_path,
            )
    return {
        "schema": "court_weather_sun_shard_result_v1",
        "peak_vram_mib": result["torch_reserved_bytes"] / 2**20,
    }


def run(args: argparse.Namespace) -> None:
    frozen = FrozenViews.read(args.inputs, VIEW_SHA)
    if args.request is not None:
        if args.calibration_effect is not None:
            raise ValueError("Use --calibration-effect for calibration only")
        request = json.loads(args.request.read_text())
        if (
            request["schema"] != "court_weather_sun_shard_request_v1"
            or request["condition"] != "W2"
            or request["view_manifest_sha256"] != frozen.sha
        ):
            raise ValueError("Expected a W2 request for the frozen training views")
        inventory = request_samples(frozen, "train")
        samples = request["samples"]
        rows = [inventory[s["base_sample_id"]] for s in samples]
        if len({row["base_sample_id"] for row in rows}) != len(rows) or samples != [
            sample_spec(row) for row in rows
        ]:
            raise ValueError("W2 shard differs from the frozen edit inventory")
        settings, checkpoint = (
            resolve_pin(args.request.parent, request[key])
            for key in ("settings", "checkpoint")
        )
        output, receipt = (
            Path(request["output_directory"]),
            Path(request["result_path"]),
        )
    else:
        if args.settings is None or args.checkpoint is None or args.output is None:
            raise ValueError(
                "Calibration requires --settings, --checkpoint and --output"
            )
        rows = calibration_samples(frozen, args.calibration_effect)
        settings, checkpoint = args.settings, args.checkpoint
        output, receipt = args.output, args.output.with_suffix(".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() or receipt.exists():
            raise FileExistsError(output)
    result = render_samples(args, frozen, rows, (settings, checkpoint), output)
    receipt.write_text(json.dumps(result, allow_nan=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "vendor-python", "vendor-source"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in (
        "request",
        "settings",
        "checkpoint",
        "output",
        "retain-layers",
        "strength-scene-root",
    ):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--calibration-effect", choices=("rain", "fog"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
