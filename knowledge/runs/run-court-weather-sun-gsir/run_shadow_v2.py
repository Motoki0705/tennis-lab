"""Measure the v2 direct-light gate on the frozen B00 geometry and caster box."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from make_request import write_json
from run_gsir import check_file, check_request, read_json, sha256
from run_observation import runtime

RUN_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--output", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--sweep-bias", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit this measurement through the shared training queue")
    production = args.campaign / "gsir/production-30k-v1"
    request = production / "shadow-30000/request.json"
    probe = production / "shadow-30000/probe.json"
    arrays = args.campaign / "gsir/observation-v1/arrays.npz"
    evidence = read_json(RUN_DIR / "production-evidence.json", "tennis_s1_production_geometry_evidence_v1")
    observation = read_json(RUN_DIR / "observation-evidence.json", "tennis_s1_capture_observation_evidence_v1")
    if observation["geometry_sha256"] != evidence["final_geometry_sha256"]:
        raise ValueError("The capture contributions refer to a different geometry")
    shadow, geometry = evidence["queue_runs"][-1], evidence["queue_runs"][-2]
    if (shadow["stage"], geometry["stage"]) != ("shadow-30000", "geometry-30000"):
        raise ValueError("The recorded production stages do not identify the required checkpoints")
    check_file(request, shadow["request_sha256"])
    check_file(probe, shadow["output_sha256"])
    check_file(arrays, observation["capture_arrays_sha256"])
    check_file(production / "runtime.json", evidence["runtime_pin_sha256"])
    source = read_json(request, "tennis_s1_request_v1")
    check_request(source)
    if source["geometry"]["sha256"] != geometry["output_sha256"]:
        raise ValueError("The shadow request and completed geometry receipt disagree")
    check_file(Path(source["geometry"]["path"]), geometry["output_sha256"])
    baseline_args: list[str | Path] = []
    files = ("v2.json", "samples.npz", "metrics.jsonl")
    if args.sweep_bias:
        baseline_root = args.campaign / "gsir/shadow-v2-baseline-v1"
        baseline = read_json(
            RUN_DIR / "shadow-v2-baseline-evidence.json", "tennis_s1_shadow_v2_baseline_evidence_v1",
        )
        check_file(baseline_root / "receipt.json", baseline["receipt_sha256"])
        baseline_path = baseline_root / "v2.json"
        check_file(baseline_path, baseline["receipt"]["files"]["v2.json"])
        result = read_json(baseline_path, "tennis_s1_shadow_v2_v1")
        if (result["decision"] != "floor_self_shadow"
                or result["geometry_sha256"] != evidence["final_geometry_sha256"]
                or result != baseline["measurement"]):
            raise ValueError("The completed baseline must attribute the fixed geometry failures to self-shadow")
        baseline_args = ["--baseline", baseline_path]
        files = ("bias-sweep.json", "metrics.jsonl")
    checkout, python, environment = runtime(
        args.campaign / "vendor/gsir", production / "runtime.json", "shadow_v2",
    )
    if args.preflight:
        print("Pinned geometry, eight shadow conditions and capture contributions verified")
        if args.sweep_bias:
            print("Completed floor self-shadow baseline verified")
        return
    subprocess.run([
        python, "-B", "-m", "tennis_s1.shadow_v2", "--request", request, "--probe", probe,
        "--observation-arrays", arrays, "--output", args.output, *baseline_args,
    ], cwd=checkout, env=environment, check=True)
    write_json(args.output / "receipt.json", {
        "schema": "tennis_s1_shadow_v2_receipt_v1", "run_id": os.environ["TENNIS_RUN_ID"],
        "geometry_sha256": evidence["final_geometry_sha256"],
        "fork_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "files": {name: sha256(args.output / name) for name in files},
    })


if __name__ == "__main__":
    main()
