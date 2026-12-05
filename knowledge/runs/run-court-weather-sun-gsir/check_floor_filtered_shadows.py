"""Run the A4 direct-shadow check against the frozen original v2 measurement."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from make_request import reference, write_json
from production_appearance import REPO, checked_path
from production_floor_apron import A2_PLAN_SCHEMA, RENDER, open_plan, vendor_invocation
from run_gsir import (
    check_file,
    check_native_sources,
    check_request,
    read_json,
    sha256,
    verify_checkout,
)

RUN = Path(__file__).resolve().parent
PLAN = "tennis_s1_floor_filtered_gate_plan_v1"
RESULT = "tennis_s1_floor_filtered_gate_v1"
RECEIPT = "tennis_s1_floor_filtered_gate_receipt_v1"
GPU = RUN / "check_floor_filtered_shadows_gpu.py"


def prepare(campaign: Path, path: Path) -> None:
    source = campaign / "gsir"
    a3 = read_json(
        RUN / "floor-apron-qa-evidence.json", "tennis_s1_floor_apron_diagnosis_v1"
    )
    a3_path = source / "appearance-floor-apron-v1/plan.json"
    plan, _, _ = open_plan(a3_path, a3["plan_sha256"])
    a2 = read_json(checked_path(plan["a2_plan"]), A2_PLAN_SCHEMA)
    render_path = a3_path.parent / "qa/irradiance-receipt.json"
    check_file(render_path, a3["inputs"]["a3_irradiance_receipt"])
    request_path = checked_path(read_json(render_path, RENDER)["request"])
    request = read_json(request_path, "tennis_s1_request_v1")
    _, bundle = check_request(request)
    evidence = read_json(
        RUN / "shadow-v2-bias-evidence.json", "tennis_s1_shadow_v2_bias_evidence_v1"
    )
    baseline = source / "shadow-v2-bias-v1/bias-sweep.json"
    check_file(baseline, evidence["receipt"]["files"]["bias-sweep.json"])
    if (
        read_json(baseline, "tennis_s1_shadow_v2_bias_sweep_v1")
        != evidence["measurement"]
    ):
        raise ValueError("The v2 baseline differs from the committed measurement")
    observation = read_json(
        RUN / "observation-evidence.json", "tennis_s1_capture_observation_evidence_v1"
    )
    arrays = source / "observation-v1/arrays.npz"
    check_file(arrays, observation["capture_arrays_sha256"])
    if observation["geometry_sha256"] != evidence["measurement"]["geometry_sha256"]:
        raise ValueError("Capture contributions must use the same v2 geometry")
    selected = next(
        row for row in evidence["measurement"]["candidates"] if row["texels"] == 2
    )
    lights = {}
    for name in selected["lights"]:
        light = Path(request["lights"]) / f"{name}.json"
        check_file(light, bundle["files"][f"lights/{name}.json"])
        lights[name] = reference(light)
    if {name.rsplit("-i", 1)[0] for name in lights} != {
        f"a{azimuth:03}-e{elevation}"
        for azimuth in (0, 90, 180, 270)
        for elevation in (45, 75)
    } or len(lights) != 8:
        raise ValueError("The survey must contain the eight frozen v2 conditions")
    write_json(
        path,
        {
            "schema": PLAN,
            "a3_plan": reference(a3_path),
            "a3_render": reference(render_path),
            "request": reference(request_path),
            "baseline": reference(baseline),
            "observation": reference(arrays),
            "lights": lights,
            "guard": a2["resource_guard"],
            "vendor": reference(RUN / "a4/vendor.json"),
            "source": reference(Path(__file__)),
            "gpu": reference(GPU),
        },
    )
    print(f"{sha256(path)}  {path}")


def filtered_runtime(
    plan: dict[str, Any], base: dict[str, Any], pin: dict[str, Any]
) -> tuple[Path, Path, dict[str, str]]:
    _, python, runtime = vendor_invocation(plan, base)
    if (pin["base_commit"], pin["wheel_sha256"]) != (
        runtime["fork_commit"],
        runtime["wheel_sha256"],
    ):
        raise ValueError("A4 must preserve the A3 irradiance runtime and native wheel")
    checkout = Path(base["vendor"]) / "GS-IR-floor-filtered"
    verify_checkout(checkout, pin["fork_commit"])
    check_native_sources(checkout, pin["native_build_commit"], pin["fork_commit"])
    env = dict(runtime["environment"])
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(checkout)))
    if not python.is_file() or not shutil.which("nvidia-smi", path=env["PATH"]):
        raise ValueError("The queue interpreter or GPU monitor is unavailable")
    return checkout, python, env


def open_gate_plan(
    path: Path, expected: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    check_file(path, expected)
    gate = read_json(path, PLAN)
    for ref in (
        gate["source"],
        gate["gpu"],
        gate["guard"],
        gate["a3_render"],
        gate["baseline"],
        gate["observation"],
        *gate["lights"].values(),
    ):
        checked_path(ref)
    a3, base, _ = open_plan(checked_path(gate["a3_plan"]), gate["a3_plan"]["sha256"])
    request = read_json(checked_path(gate["request"]), "tennis_s1_request_v1")
    check_request(request)
    for key in ("material", "bake"):
        checked_path(request[key])
    pin = read_json(checked_path(gate["vendor"]), "tennis_s1_floor_filtered_vendor_v1")
    return gate, a3, base, pin


def execute(path: Path, expected: str, preflight: bool) -> None:
    gate, a3, base, pin = open_gate_plan(path, expected)
    checkout, python, env = filtered_runtime(a3, base, pin)
    if preflight:
        print(f"Eight v2 lights and A4 fork {pin['fork_commit']} verified")
        return
    run_id = os.environ.get("TENNIS_RUN_ID")
    if not run_id:
        raise RuntimeError(
            "Submit the direct-shadow check through the shared GPU queue"
        )
    output = path.parent / "gate"
    subprocess.run(
        [python, "-B", checked_path(gate["gpu"]), path, output],
        cwd=checkout,
        env=env,
        check=True,
    )
    result_path = output / "filtered-gate.json"
    result = read_json(result_path, RESULT)
    if result["lights"].keys() != gate["lights"].keys():
        raise ValueError("Incomplete A4 comparison")
    write_json(
        output / "receipt.json",
        {
            "schema": RECEIPT,
            "run_id": run_id,
            "plan_sha256": expected,
            "fork_commit": pin["fork_commit"],
            "wheel_sha256": pin["wheel_sha256"],
            "result": reference(result_path),
            "metrics": reference(output / "metrics.jsonl"),
            "passed": result["passed"],
        },
    )
    print(f"A4 direct shadow checks {result['checks']}")


def guarded_command(
    guard: dict[str, str], report: Path, entry: Path, *arguments: str
) -> str:
    python = str(REPO / ".venv/bin/python")
    return shlex.join(
        [
            "/usr/bin/systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "-p",
            "MemoryMax=10G",
            "/usr/bin/timeout",
            "--signal=TERM",
            "--kill-after=10s",
            "3500s",
            "/usr/bin/env",
            f"PYTHONPATH={REPO}",
            "PYTHONDONTWRITEBYTECODE=1",
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
            "PATH=/usr/lib/wsl/lib:/usr/bin:/bin",
            python,
            "-B",
            str(checked_path(guard)),
            "--report",
            str(report),
            "--",
            python,
            "-B",
            str(entry),
            *arguments,
        ]
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    new = actions.add_parser("prepare")
    new.add_argument("--campaign", type=Path, required=True)
    new.add_argument("--plan", type=Path, required=True)
    for name in ("run", "command"):
        action = actions.add_parser(name)
        action.add_argument("--plan", type=Path, required=True)
        action.add_argument("--plan-sha256", required=True)
    actions.choices["run"].add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    path = args.plan.resolve()
    if args.action == "prepare":
        prepare(args.campaign.resolve(), path)
    elif args.action == "command":
        check_file(path, args.plan_sha256)
        gate = read_json(path, PLAN)
        print(
            guarded_command(
                gate["guard"],
                path.parent / "gate-resource.json",
                Path(__file__).resolve(),
                "run",
                "--plan",
                str(path),
                "--plan-sha256",
                args.plan_sha256,
            )
        )
    else:
        execute(path, args.plan_sha256, args.preflight)


if __name__ == "__main__":
    main()
