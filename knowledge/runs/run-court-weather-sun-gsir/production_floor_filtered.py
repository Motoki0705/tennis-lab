"""Prepare A4 relighting with the frozen A3 floor mask and a filtered direct light."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from check_floor_filtered_shadows import (
    PLAN as GATE_PLAN,
)
from check_floor_filtered_shadows import (
    RECEIPT as GATE_RECEIPT,
)
from check_floor_filtered_shadows import (
    RESULT as GATE_RESULT,
)
from check_floor_filtered_shadows import (
    filtered_runtime,
    guarded_command,
    open_gate_plan,
)
from make_request import reference, write_json
from production_appearance import QA_SCHEMA, REPO, checked_path
from production_floor_apron import (
    A2_PLAN_SCHEMA,
    A2_RENDER,
    RENDER,
    prepare_receivers,
    views,
)
from production_floor_ratio import RENDER_STAGES, source_request, validate_score
from run_gsir import check_file, check_request, read_json, sha256
from trace_stripe_shadows import PLAN as TRACE_PLAN

RUN = Path(__file__).resolve().parent
PLAN = "tennis_s1_floor_filtered_render_plan_v2"
PASS = "tennis_s1_floor_filtered_qa_pass_v1"
SCOPE = "v2_real"


def prepare(gate_path: Path, gate_sha: str, path: Path) -> None:
    gate, _, base, pin = open_gate_plan(gate_path, gate_sha)
    direct_ref = reference(gate_path.parent / "gate/receipt.json")
    require_direct(
        {"direct_receipt": direct_ref, "gate_plan": reference(gate_path)}, pin
    )
    template = read_json(checked_path(gate["request"]), "tennis_s1_request_v1")
    del template["floor_receivers"]
    requests = {
        name: {
            **source_request(name, base, template, path.parent / name),
            "floor_shadow_casters": SCOPE,
        }
        for name in ("qa", *RENDER_STAGES)
    }
    assigned = [row for name in RENDER_STAGES for row in requests[name]["views"]]
    if (
        any(len(requests[name]["views"]) != 256 for name in RENDER_STAGES)
        or len({row["base_sample_id"] for row in assigned}) != 1024
        or assigned != base["assignments"]["train"]
        or requests["qa"]["views"] != template["views"]
        or len(template["views"]) != 32
    ):
        raise ValueError(
            "A4 must preserve all frozen calibration and training assignments"
        )
    classified = read_json(
        RUN / "stripe-shadow-caster-evidence.json",
        "tennis_s1_stripe_shadow_caster_summary_v1",
    )
    stripes = gate_path.parent.parent / "stripe-shadow-trace-v1/plan.json"
    check_file(stripes, classified["plan_sha256"])
    if read_json(stripes, TRACE_PLAN)["a3_plan"] != gate["a3_plan"]:
        raise ValueError("The A3 figure must use the original failed calibration")
    check_file(stripes.parent / "traced/receipt.json", classified["receipt_sha256"])
    refs = {}
    for name, request in requests.items():
        check_request(request)
        request_path = path.parent / "requests" / f"{name}.json"
        write_json(request_path, request)
        refs[name] = reference(request_path)
    write_json(
        path,
        {
            "schema": PLAN,
            "gate_plan": reference(gate_path),
            "requests": refs,
            "source": reference(Path(__file__)),
            "qa_analysis": reference(RUN / "score_floor_filtered.py"),
            "figure_source": reference(RUN / "summarize_stripe_shadows.py"),
            "stripe_plan": reference(stripes),
            "stripe_receipt": reference(stripes.parent / "traced/receipt.json"),
            "direct_receipt": direct_ref,
            "qa_receipt": str(path.parent / "qa/qa-pass.json"),
        },
    )
    plan_sha = sha256(path)
    write_json(
        path.with_name("generation-jobs.json"),
        {
            "schema": "tennis_s1_floor_filtered_generation_jobs_v1",
            "plan": reference(path),
            "required_receipts": [
                str(gate_path.parent / "gate/receipt.json"),
                str(path.parent / "qa/qa-pass.json"),
            ],
            "jobs": [
                {
                    "name": f"i2710-gsir-floor-filtered-{name}",
                    "cwd": str(REPO),
                    "resource": "all",
                    "edited_views": 256,
                    "request": refs[name],
                    "command": command(gate["guard"], path, plan_sha, name),
                }
                for name in RENDER_STAGES
            ],
        },
    )
    print(f"{plan_sha}  {path}")


def command(guard: dict[str, str], path: Path, plan_sha: str, name: str) -> str:
    return guarded_command(
        guard,
        path.parent / name / "resource.json",
        Path(__file__).resolve(),
        "stage",
        "--plan",
        str(path),
        "--plan-sha256",
        plan_sha,
        "--name",
        name,
    )


def open_render_plan(
    path: Path, plan_sha: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    check_file(path, plan_sha)
    plan = read_json(path, PLAN)
    checked_path(plan["source"])
    checked_path(plan["qa_analysis"])
    checked_path(plan["figure_source"])
    return plan, read_json(checked_path(plan["gate_plan"]), GATE_PLAN)


def require_direct(plan: dict[str, Any], pin: dict[str, Any]) -> dict[str, str]:
    direct = plan["direct_receipt"]
    receipt = read_json(checked_path(direct), GATE_RECEIPT)
    checked_path(receipt["metrics"])
    result = read_json(checked_path(receipt["result"]), GATE_RESULT)
    gate = read_json(checked_path(plan["gate_plan"]), GATE_PLAN)
    lights = result["lights"]
    post_keys = {key for key in gate["lights"] if key.startswith(("a090-", "a270-"))}
    if (
        (receipt["plan_sha256"], receipt["fork_commit"], receipt["wheel_sha256"])
        != (plan["gate_plan"]["sha256"], pin["fork_commit"], pin["wheel_sha256"])
        or len(lights) != 8
        or lights.keys() != gate["lights"].keys()
        or len(post_keys) != 4
        or any(
            lights[key].get("net_post", {}).get("pass") is not True for key in post_keys
        )
    ):
        raise ValueError("A4 requires the eight frozen lights and passing post shadows")
    for key, row in lights.items():
        lost = row["v2_real_became_lit"]
        added = row["v2_false_stayed_shadowed"]
        if (
            row["a4_false"] != 0
            or row["v2_lit_became_shadowed"] != 0
            or not 0 <= lost <= row["v2_real"]
            or not 0 <= added <= row["v2_false"]
            or row["a4_real"] != row["v2_real"] - lost + added
        ):
            raise ValueError(
                f"{key}: A4 real-shadow additions must all come from v2 false shadows"
            )
    return direct


def require_qa(
    path: Path, plan_sha: str, plan: dict, base: dict, a3: dict, direct: dict
) -> None:
    qa = path.parent / "qa"
    receipt_path = Path(plan["qa_receipt"])
    if not receipt_path.is_file():
        raise ValueError("Generation requires a passing A4 32-view QA receipt")
    receipt = read_json(receipt_path, PASS)
    report_path = qa / "geometry-qa.json"
    if (receipt["plan_sha256"], receipt["direct_receipt"], receipt["passed"]) != (
        plan_sha,
        direct,
        True,
    ):
        raise ValueError(
            "The passing QA receipt must correspond to this A4 direct-light check"
        )
    check_file(report_path, receipt["report_sha256"])
    check_file(qa / "irradiance-receipt.json", receipt["irradiance_receipt_sha256"])
    a2 = read_json(checked_path(a3["a2_plan"]), A2_PLAN_SCHEMA)
    validate_score(qa, a2, base, read_json(report_path, QA_SCHEMA))


def all_receiver_points(prepared: Any, prior: Any) -> np.ndarray:
    """Restore A2 rows in the order of the saved A3 calibration receivers."""
    old_rows = prepared["a2_row"]
    reused = old_rows >= 0
    points = np.empty((len(old_rows), 3), dtype=np.float32)
    points[~reused] = prepared["points_nht"]
    points[reused] = prior["points_nht"][old_rows[reused]]
    return points


def calibration_receivers(request: dict, directory: Path, gate: dict, a3: dict) -> dict:
    saved = read_json(checked_path(gate["a3_render"]), RENDER)
    prior = read_json(checked_path(a3["a2_calibration"]), A2_RENDER)
    if saved["a2_calibration"] != a3["a2_calibration"]:
        raise ValueError(
            "A3 and A2 receiver rows must have the recorded correspondence"
        )
    refs = {}
    for pair in request["views"]:
        key = pair["base_sample_id"]
        with (
            np.load(
                checked_path(saved["receivers"][key]), allow_pickle=False
            ) as a3_rows,
            np.load(
                checked_path(prior["receivers"][key]), allow_pickle=False
            ) as a2_rows,
        ):
            path = directory / "receivers" / f"{key}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez(
                    stream,
                    points_nht=all_receiver_points(a3_rows, a2_rows),
                    indices=a3_rows["indices"],
                    areas=a3_rows["areas"],
                    regions=a3_rows["regions"],
                    a2_row=np.full(len(a3_rows["indices"]), -1, dtype=np.int32),
                )
        refs[key] = reference(path)
    return refs


def stage(path: Path, plan_sha: str, name: str) -> None:
    run_id = os.environ.get("TENNIS_RUN_ID")
    if not run_id:
        raise RuntimeError("Submit A4 illumination through the shared GPU queue")
    plan, _ = open_render_plan(path, plan_sha)
    gate_ref = plan["gate_plan"]
    gate, a3, base, pin = open_gate_plan(checked_path(gate_ref), gate_ref["sha256"])
    direct = require_direct(plan, pin)
    if name != "qa":
        require_qa(path, plan_sha, plan, base, a3, direct)
    request = read_json(checked_path(plan["requests"][name]), "tennis_s1_request_v1")
    check_request(request)
    if request["floor_shadow_casters"] != SCOPE or not Path(
        request["output"]
    ).is_relative_to(path.parent / name):
        raise ValueError("A4 requires the filtered direct light and a dedicated output")
    directory = path.parent / name
    checkout, python, environment = filtered_runtime(a3, base, pin)
    if name == "qa":
        receiver_files = calibration_receivers(request, directory, gate, a3)
    else:
        receiver_files = prepare_receivers(request, base, directory, None)
    request_path, metrics = directory / "request.json", directory / "metrics.jsonl"
    write_json(request_path, {**request, "floor_receivers": receiver_files})
    subprocess.run(
        [
            python,
            "-B",
            "-m",
            "tennis_s1",
            "--request",
            request_path,
            "--sha256",
            sha256(request_path),
            "--metrics",
            metrics,
        ],
        cwd=checkout,
        env=environment,
        check=True,
    )
    expected = {
        f"{row['base_sample_id']}--{row['light_id']}.npz" for row in request["views"]
    }
    source = Path(request["output"])
    details = json.loads(metrics.read_bytes())
    if (
        details["status"] != "completed"
        or details["floor_shadow_casters"] != SCOPE
        or {p.name for p in source.glob("*.npz")} != expected
    ):
        raise ValueError("Incomplete filtered floor illuminations")
    result = {
        "schema": RENDER,
        "plan_sha256": plan_sha,
        "direct_receipt": direct,
        "run_id": run_id,
        "fork_commit": pin["fork_commit"],
        "wheel_sha256": pin["wheel_sha256"],
        "request": reference(request_path),
        "metrics": reference(metrics),
        "a2_calibration": None,
        "receivers": receiver_files,
        "views": {name: reference(source / name) for name in sorted(expected)},
    }
    receipt_path = directory / "irradiance-receipt.json"
    write_json(receipt_path, result)
    if name != "qa":
        write_json(
            directory / "floor-filtered-shard.json",
            {
                "schema": "tennis_s1_floor_filtered_shard_v1",
                "plan_sha256": plan_sha,
                "render_receipt_sha256": sha256(receipt_path),
                "views": [record for record, *_ in views(directory, base, result)],
            },
        )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "stage", "command"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--gate-plan", type=Path)
    cli.add_argument("--name", choices=("qa", *RENDER_STAGES), default="qa")
    args = cli.parse_args()
    path = args.plan.resolve()
    if args.action == "prepare":
        if args.gate_plan is None:
            cli.error("prepare requires --gate-plan and its SHA-256")
        prepare(args.gate_plan.resolve(), args.plan_sha256, path)
    elif args.action == "stage":
        stage(path, args.plan_sha256, args.name)
    else:
        _, gate = open_render_plan(path, args.plan_sha256)
        print(command(gate["guard"], path, args.plan_sha256, args.name))


if __name__ == "__main__":
    main()
