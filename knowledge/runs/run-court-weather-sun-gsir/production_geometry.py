"""Continue the pinned B00 geometry and compare the same eight sun directions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from make_request import request
from run_gsir import (
    check_benchmark_extension,
    check_file,
    check_request,
    execute,
    read_json,
    sha256,
    verify_runtime,
)

STEPS = (7000, 10000, 12500, 15000, 18000, 21000, 24000, 27000, 30000)
HISTORICAL = Path(__file__).with_name("caster-box-evidence.json")


def geometry_receipt(directory: Path, step: int, pin_sha: str, view_sha: str) -> dict[str, Any]:
    receipt = read_json(directory / "receipt.json", "tennis_s1_stage_receipt_v1")
    check_file(directory / "request.json", receipt["request_sha256"])
    metrics_path = directory / "metrics.jsonl"
    check_file(metrics_path, receipt["metrics_sha256"])
    metrics = json.loads(metrics_path.read_bytes())
    if (
        receipt["stage"] != "geometry"
        or receipt["runtime_lock_sha256"] != pin_sha
        or receipt["view_manifest_sha256"] != view_sha
        or metrics["status"] != "completed"
        or metrics["last_step"] != step
        or metrics["checkpoint_sha256"] != receipt["output_files"]["geometry.pt"]
        or metrics["captures_available"] != 429
    ):
        raise ValueError(f"{directory}: expected completed geometry at step {step} with the pinned inputs")
    return receipt


def prepare(campaign: Path, attempt: Path, stage_dir: Path, step: int | None, *, preview_shadow: bool = False) -> None:
    historical = read_json(HISTORICAL, "tennis_s1_caster_box_evidence_v1")
    benchmark = campaign / "gsir/benchmark-box-v1"
    benchmark_pin = benchmark.parent / "benchmark-box-runtime.json"
    original = benchmark / "geometry-7000"
    shadow_base = benchmark / "shadow-post-7000/request.json"
    for label, directory in (("geometry-7000", original), ("shadow-post-7000", shadow_base.parent)):
        evidence = historical["stages"][label]
        check_file(directory / "receipt.json", evidence["receipt_sha256"])
        check_file(directory / "request.json", evidence["receipt"]["request_sha256"])
    shadow_settings = read_json(shadow_base, "tennis_s1_request_v1")
    freeze = read_json(original / "request.json", "tennis_s1_request_v1")["config"]
    pin = attempt / "runtime.json"
    if step is not None:
        source_step = STEPS[STEPS.index(step) - 1]
    else:
        source_step = STEPS[0] if preview_shadow else STEPS[-1]
    promote = source_step == STEPS[0]
    source = original if promote else attempt / f"geometry-{source_step}"
    source_pin = benchmark_pin if promote else pin
    completed = geometry_receipt(
        source, source_step, sha256(source_pin), historical["stages"]["geometry-7000"]["receipt"]["view_manifest_sha256"]
    )
    old_request = read_json(source / "request.json", "tennis_s1_request_v1")
    if old_request["stop_after_step"] != source_step or Path(old_request["output"]) != source / "geometry.pt":
        raise ValueError("The geometry receipt and previous request disagree")
    stage = "shadow_probe" if step is None else "geometry"
    receivers = Path(shadow_settings["shadow"]["receiver_plan"]["path"])
    request_path = stage_dir / "request.json"
    request(argparse.Namespace(
        campaign=campaign, scene_sha256=freeze["scene_sha256"], lighting_sha256=freeze["lighting_sha256"],
        mode="production", stage=stage, pin=pin, request=request_path,
        output=stage_dir / ("probe.json" if step is None else "geometry.pt"),
        resume=(source / "geometry.pt") if step is not None else None,
        geometry=(source / "geometry.pt") if step is None else None,
        stop_after_step=step, extend_from_request=(source / "request.json") if promote and step is not None else None,
        extend_from_pin=source_pin if promote and step is not None else None, shadow_receivers=receivers,
    ))
    planned = read_json(request_path, "tennis_s1_request_v1")
    ref = planned["geometry" if step is None else "resume"]
    if ref["sha256"] != completed["output_files"]["geometry.pt"]:
        raise ValueError("Resume checkpoint does not match its completed receipt")
    if not promote and planned["config"] != old_request["config"]:
        raise ValueError("The production step changed a frozen configuration")
    if step is None and any(planned[key] != shadow_settings[key] for key in ("split", "views", "shadow")):
        raise ValueError("Shadow probe changed the receiver plan, settings or frozen views")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "shadow", *(str(step) for step in STEPS[1:])))
    parser.add_argument("--campaign", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--attempt", required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    attempt, campaign = args.attempt, args.campaign
    vendor, pin = campaign / "vendor/gsir", attempt / "runtime.json"
    if args.stage == "preflight":
        runtime = read_json(pin, "tennis_s1_runtime_v1")
        checkout, _, _ = verify_runtime(vendor, runtime)
        for name, step in (("first-geometry", STEPS[1]), ("shadow-preview", None)):
            directory = attempt / "preflight" / name
            prepare(campaign, attempt, directory, step, preview_shadow=step is None)
            value = read_json(directory / "request.json", "tennis_s1_request_v1")
            check_request(value)
            check_benchmark_extension(value, checkout, runtime)
        return
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit geometry and shadow measurement through the shared training queue")
    step = None if args.stage == "shadow" else int(args.stage)
    directory = attempt / ("shadow-30000" if step is None else f"geometry-{step}")
    prepare(campaign, attempt, directory, step)
    request_path = directory / "request.json"
    execute(argparse.Namespace(
        vendor=vendor, pin=pin, request=request_path, request_sha256=sha256(request_path),
        metrics=directory / "metrics.jsonl", receipt=directory / "receipt.json",
    ))


if __name__ == "__main__":
    main()
