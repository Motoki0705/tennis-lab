"""Run a pinned B00 generation plan and prepare its edit-only publisher bundle."""

from __future__ import annotations

import argparse
import fcntl
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg, sha256

from src.synthetic_data_generation.dataset.court.scale.core import digest
from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

PLAN_SCHEMA = "court_weather_sun_generation_plan_v1"
REQUEST_SCHEMA = "court_weather_sun_shard_request_v1"
RESULT_SCHEMA = "court_weather_sun_shard_result_v1"
RECEIPT_SCHEMA = "court_weather_sun_shard_receipt_v1"
ATTEMPT_SCHEMA = "court_weather_sun_shard_attempt_v1"
EDIT_AXIS = {"W1": "weather", "W2": "weather", "S1": "sun", "S2": "sun"}


class ShardFailed(ValueError):
    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = code if code > 0 else 128 - code


def _edit_inventory(views: FrozenViews, condition: str) -> list[dict[str, Any]]:
    axis = EDIT_AXIS[condition]
    items = []
    for row in views.rows("train"):
        if row["edit"] is None:
            continue
        edit = row["edit"][axis]
        if not isinstance(edit, dict) or not edit:
            raise ValueError(f"Missing {axis} assignment for {row['base_sample_id']}.")
        camera = SceneCamera.from_dict(row["camera"])
        pose = RigidTransform(tuple(row["camera_to_nht_scene"]))
        items.append(
            {
                "base_sample_id": row["base_sample_id"],
                "a0_jpeg_sha256": row["a0_jpeg"]["sha256"],
                "width": camera.width,
                "height": camera.height,
                "K": list(camera.intrinsics),
                "camera_to_nht_scene": pose.to_list(),
                axis: edit,
            }
        )
    if not items:
        raise ValueError("No edited training IDs in the frozen view manifest.")
    return items


def _file_pin(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": file_sha256(path)}


def _pins_match(pins: dict[str, Any]) -> None:
    for name, pin in pins.items():
        if file_sha256(Path(pin["path"])) != pin["sha256"]:
            raise ValueError(f"{name} changed during generation.")


def _generator_info(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = read_json(path)
    if (
        set(info) != {"generator_commit", "dependencies", "weights"}
        or not isinstance(info["generator_commit"], str)
        or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", info["generator_commit"])
        or not all(isinstance(info[key], dict) for key in ("dependencies", "weights"))
    ):
        raise ValueError(
            "Generator info requires a full commit and objects for dependencies/weights."
        )
    return info


def _regular_files(directory: Path) -> dict[str, Path]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Expected a regular image directory: {directory}")
    entries = {path.name: path for path in directory.iterdir()}
    if any(item.is_symlink() or not item.is_file() for item in entries.values()):
        raise ValueError(f"Expected only regular image files in {directory}.")
    return entries


def _validate_outputs(
    directory: Path,
    samples: list[dict[str, Any]],
    errors: dict[str, str],
) -> dict[str, str]:
    found = _regular_files(directory)
    expected = {sample["base_sample_id"] + ".jpg": sample for sample in samples}
    for missing in sorted(expected.keys() - found.keys()):
        errors[expected[missing]["base_sample_id"]] = "Missing required JPEG."
    if extra := sorted(found.keys() - expected.keys()):
        raise ValueError(f"Unexpected image files: {extra}")
    hashes = {}
    for name, sample in expected.items():
        key = sample["base_sample_id"]
        if name not in found:
            continue
        try:
            data = found[name].read_bytes()
            image_sha = sha256(data)
            if image_sha == sample["a0_jpeg_sha256"]:
                raise ValueError("Edited JPEG equals the original A0 bytes.")
            decode_jpeg(data, IMAGE_SIZE)
            hashes[key] = image_sha
        except (OSError, ValueError) as exc:
            errors[key] = str(exc)
    if errors:
        raise ValueError(
            f"Invalid JPEGs for {len(errors)} required IDs. First error: {next(iter(errors.values()))}"
        )
    return hashes


def _verify_saved_images(directory: Path, hashes: dict[str, str]) -> None:
    found = _regular_files(directory)
    expected = {key + ".jpg": image_sha for key, image_sha in hashes.items()}
    if found.keys() != expected.keys() or any(
        file_sha256(found[file]) != value for file, value in expected.items()
    ):
        raise ValueError(f"Committed JPEG inventory or hash changed: {directory}")


def _read_report(path: Path) -> float | None:
    report = read_json(path)
    if set(report) != {"schema", "peak_vram_mib"} or report["schema"] != RESULT_SCHEMA:
        raise ValueError("Vendor result schema mismatch.")
    peak = report["peak_vram_mib"]
    if peak is not None and (
        type(peak) not in {int, float} or not math.isfinite(peak) or peak < 0
    ):
        raise ValueError(
            "Vendor peak_vram_mib must be null or finite and non-negative."
        )
    return None if peak is None else float(peak)


def _run_one(
    root: Path,
    destination: Path,
    plan: dict[str, Any],
    input_sha: str,
    number: int,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    attempts = root / "attempts" / destination.name
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = 1 + max(
        (int(p.stem) for p in attempts.glob("*.json") if p.stem.isdecimal()), default=0
    )
    attempt_file = attempts / f"{attempt:03d}.json"
    attempt_info = {
        "schema": ATTEMPT_SCHEMA,
        "attempt": attempt,
        "shard_index": number,
        "method": plan["method"],
        "condition": plan["condition"],
        "checkpoint_sha256": plan["pins"]["checkpoint"]["sha256"],
        "input_sha256": input_sha,
        "base_sample_ids": [sample["base_sample_id"] for sample in samples],
    }
    save_json_atomic({**attempt_info, "status": "started"}, attempt_file)
    started = monotonic()
    errors: dict[str, str] = {}
    try:
        with TemporaryDirectory(dir=root, prefix=".shard-") as temporary:
            stage = Path(temporary) / "shard"
            images = stage / "images"
            images.mkdir(parents=True)
            vendor_result = stage / "vendor-result.json"
            request = stage / "request.json"
            save_json_atomic(
                {
                    **attempt_info,
                    "schema": REQUEST_SCHEMA,
                    "view_manifest_sha256": plan["view_manifest_sha256"],
                    "sample_camera_convention": "OpenCV x-right y-down z-forward, row-major K and NHT camera-to-scene",
                    "checkpoint": plan["pins"]["checkpoint"],
                    "settings": plan["pins"]["settings"],
                    "output_directory": str(images),
                    "result_path": str(vendor_result),
                    "samples": samples,
                },
                request,
            )
            with attempt_file.with_suffix(".log").open("wb") as log:
                process = subprocess.run(
                    [*plan["command"], "--request", str(request)],
                    check=False,
                    cwd=plan["working_directory"],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            elapsed = monotonic() - started
            if process.returncode:
                raise ShardFailed(
                    f"Vendor exited with status {process.returncode}: {attempt_file.with_suffix('.log')}",
                    process.returncode,
                )
            image_hashes = _validate_outputs(images, samples, errors)
            peak = _read_report(vendor_result)
            _pins_match(plan["pins"])
            receipt = {
                **attempt_info,
                "schema": RECEIPT_SCHEMA,
                "settings_sha256": plan["pins"]["settings"]["sha256"],
                "elapsed_seconds": elapsed,
                "peak_vram_mib": peak,
                "request_sha256": file_sha256(request),
                "vendor_result_sha256": file_sha256(vendor_result),
                "jpeg_sha256": image_hashes,
            }
            save_json_atomic(receipt, stage / "receipt.json")
            stage.rename(destination)
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        code = (
            exc.exit_code
            if isinstance(exc, ShardFailed)
            else (130 if isinstance(exc, KeyboardInterrupt) else 1)
        )
        save_json_atomic(
            {
                **attempt_info,
                "status": "failed",
                "elapsed_seconds": monotonic() - started,
                "exit_code": code,
                "error": str(exc),
                "failures": [
                    {
                        "base_sample_id": row["base_sample_id"],
                        "method": plan["method"],
                        "condition": plan["condition"],
                        "checkpoint_sha256": attempt_info["checkpoint_sha256"],
                        "attempt": attempt,
                        "error": errors.get(row["base_sample_id"], str(exc)),
                    }
                    for row in samples
                ],
            },
            attempt_file,
        )
        raise ShardFailed(
            f"Shard {number} attempt {attempt} failed: {exc}", code
        ) from exc
    save_json_atomic({**attempt_info, "status": "committed"}, attempt_file)
    return receipt


def _reusable(
    shard: Path,
    plan: dict[str, Any],
    input_sha: str,
    number: int,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    receipt: dict[str, Any] = read_json(shard / "receipt.json")
    keys = [item["base_sample_id"] for item in samples]
    if (
        receipt["schema"] != RECEIPT_SCHEMA
        or receipt["input_sha256"] != input_sha
        or receipt["shard_index"] != number
        or receipt["base_sample_ids"] != keys
        or receipt["condition"] != plan["condition"]
        or receipt["method"] != plan["method"]
        or receipt["checkpoint_sha256"] != plan["pins"]["checkpoint"]["sha256"]
        or receipt["settings_sha256"] != plan["pins"]["settings"]["sha256"]
        or receipt["request_sha256"] != file_sha256(shard / "request.json")
        or receipt["vendor_result_sha256"] != file_sha256(shard / "vendor-result.json")
        or set(receipt["jpeg_sha256"]) != set(keys)
        or any(
            receipt["jpeg_sha256"][item["base_sample_id"]] == item["a0_jpeg_sha256"]
            for item in samples
        )
    ):
        raise ValueError(f"Committed shard receipt changed: {shard}")
    _verify_saved_images(shard / "images", receipt["jpeg_sha256"])
    return receipt


def _publisher_bundle(
    root: Path,
    plan: dict[str, Any],
    receipts: list[tuple[Path, dict[str, Any]]],
) -> Path:
    output = root / "publication"
    hashes = {
        key: image_sha
        for _, receipt in receipts
        for key, image_sha in receipt["jpeg_sha256"].items()
    }
    provenance = {
        **plan["generator"],
        "settings": {
            "generator_settings": plan["settings"],
            "method": plan["method"],
            "condition": plan["condition"],
            "view_manifest_sha256": plan["view_manifest_sha256"],
            "plan_sha256": digest(plan),
            "checkpoint_sha256": plan["pins"]["checkpoint"]["sha256"],
            "settings_sha256": plan["pins"]["settings"]["sha256"],
            "shard_receipts": [
                {
                    "shard_index": record["shard_index"],
                    "sha256": file_sha256(path / "receipt.json"),
                }
                for path, record in receipts
            ],
        },
        "failed_sample_ids": [],
    }
    if output.exists():
        if read_json(output / "provenance.json") != provenance:
            raise ValueError("Committed publisher provenance changed.")
        _verify_saved_images(output / "edited-jpegs", hashes)
        return output
    with TemporaryDirectory(dir=root, prefix=".publication-") as temporary:
        stage = Path(temporary) / "bundle"
        images = stage / "edited-jpegs"
        images.mkdir(parents=True)
        for shard, receipt in receipts:
            for key in receipt["jpeg_sha256"]:
                name = key + ".jpg"
                shutil.copyfile(shard / "images" / name, images / name)
        _verify_saved_images(images, hashes)
        save_json_atomic(provenance, stage / "provenance.json")
        stage.rename(output)
    return output


def run_shards(
    views: FrozenViews,
    output: Path,
    *,
    condition: str,
    method: str,
    shard_size: int,
    checkpoint: Path,
    settings: Path,
    generator_info: Path,
    command: list[str],
) -> Path:
    if (
        condition not in EDIT_AXIS
        or not method.strip()
        or not command
        or not 64 <= shard_size <= 128
    ):
        raise ValueError(
            "Specify the method, W1/W2/S1/S2, vendor argv and shard size 64–128."
        )
    output = output.resolve()
    if output.is_relative_to(views.root):
        raise ValueError(
            "Generation output must be outside the frozen input directory."
        )
    samples = _edit_inventory(views, condition)
    plan = {
        "schema": PLAN_SCHEMA,
        "view_manifest_sha256": views.sha,
        "condition": condition,
        "method": method,
        "command": command,
        "shard_size": shard_size,
        "working_directory": str(Path.cwd()),
        "pins": {
            "checkpoint": _file_pin(checkpoint),
            "settings": _file_pin(settings),
            "generator_info": _file_pin(generator_info),
        },
        "generator": _generator_info(generator_info),
        "settings": read_json(settings),
        "samples": samples,
    }
    plan_sha = digest(plan)
    _pins_match(plan["pins"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_file = output / "plan.json"
        if plan_file.exists():
            if read_json(plan_file) != plan:
                raise ValueError(
                    "Generation inputs changed. Use a new output directory."
                )
        else:
            if any(
                path.name not in {".lock", "plan.json.tmp"} for path in output.iterdir()
            ):
                raise ValueError(
                    "Generation output contains data without a matching plan."
                )
            save_json_atomic(plan, plan_file)
        shards = output / "shards"
        shards.mkdir(exist_ok=True)
        receipts = []
        for number, start in enumerate(range(0, len(samples), shard_size)):
            chunk = samples[start : start + shard_size]
            input_sha = digest(
                {"plan_sha256": plan_sha, "shard_index": number, "samples": chunk}
            )
            shard = shards / f"{number:04d}"
            receipt = (
                _reusable(shard, plan, input_sha, number, chunk)
                if shard.exists()
                else _run_one(output, shard, plan, input_sha, number, chunk)
            )
            receipts.append((shard, receipt))
        _pins_match(plan["pins"])
        return _publisher_bundle(output, plan, receipts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--view-manifest-sha256", required=True)
    parser.add_argument("--condition", choices=tuple(EDIT_AXIS), required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--generator-info", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "command",
        help="Vendor argv after --. The runner appends --request PATH.",
        nargs=argparse.REMAINDER,
    )
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        publication = run_shards(
            FrozenViews.read(args.inputs, args.view_manifest_sha256),
            args.output,
            condition=args.condition,
            method=args.method,
            shard_size=args.shard_size,
            checkpoint=args.checkpoint,
            settings=args.settings,
            generator_info=args.generator_info,
            command=command,
        )
    except ShardFailed as exc:
        print(exc, file=sys.stderr)
        return exc.exit_code
    print(publication)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
