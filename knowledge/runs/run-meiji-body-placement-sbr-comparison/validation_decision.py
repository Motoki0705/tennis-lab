"""Freeze the solver and orientation decision before opening fixed test."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any

from fixed_inputs import PROTOCOL, head, read_json, write_json
from record_s1_orientation import load_reports, non_heading_gates, solver_selection
from replay_s1_orientation import selection_clips
from score_heading import (
    BASELINES,
    HEADING_CODE,
    MASK_DOC,
    MASK_MERGE,
    score_validation,
)

from src.utils.checksum import dual_sha256

AMENDMENT_COMMIT = "6d09a90f8fa2db9315bbc8c5e4e5ef5ab37d812a"
GATES = ("coverage_and_speed_pass", "reprojection_pass", "motion_pass", "heading_pass")


def test_cases(plan: dict[str, Any]) -> dict[str, tuple[str, str]]:
    return {
        **{f"S0_{label}": ("S0", label) for label in plan["orientation"]},
        **{
            f"S1_{label}": ("S1", label)
            for label in plan["orientation_with_s1"]["conditions"]
        },
    }


def interval_status(case: dict[str, Any]) -> dict[tuple[int, int, int, int], str]:
    result = {}
    for raw_id, player in case["diagnostics"]["players"].items():
        for interval in player["intervals"]:
            key = (
                int(raw_id),
                interval["body_segment"],
                interval["start_frame"],
                interval["end_frame"],
            )
            if key in result:
                raise ValueError(f"Duplicate support interval {key}")
            result[key] = interval["status"]
    if len(result) != case["solver_effort"]["intervals"]:
        raise ValueError("Support interval count changed")
    return result


def orientation_eligibility(
    reports: dict[str, Any], plan: dict[str, Any]
) -> dict[str, Any]:
    rules = plan["orientation_selection"]
    if (
        rules["cohort"] != "all_pinned_clips_except_test"
        or len(reports) != rules["clip_count"]
        or set(plan["test"]) & reports.keys()
        or (rules["solver"], rules["baseline"]) != ("S1", "B0")
    ):
        raise ValueError("Unexpected orientation selection cohort or baseline")
    result = {}
    for label in rules["candidates"]:
        missing = dict.fromkeys(("root", "heading", "mesh"), 0)
        speed = 0
        losses = []
        for clip, report in reports.items():
            candidate = report["cases"][label]
            base_states = interval_status(report["cases"][rules["baseline"]])
            states = interval_status(candidate)
            if states.keys() != base_states.keys():
                raise ValueError(f"Support intervals changed in {clip} {label}")
            for key, state in base_states.items():
                if state == "ok" and states[key] != "ok":
                    player, segment, start, end = key
                    losses.append(
                        {
                            "clip": clip,
                            "player": player,
                            "body_segment": segment,
                            "start_frame": start,
                            "end_frame": end,
                            "status": states[key],
                        }
                    )
            coverage = candidate["coverage"]
            speed += coverage["excessive_root_speed_player_frames"]
            for stage in missing:
                missing[stage] += coverage["validity"][stage][
                    "newly_missing_player_frames"
                ]
        result[label] = {
            "new_missing_player_frames": missing,
            "new_speed_rejected_player_frames": speed,
            "lost_baseline_converged_intervals": losses,
            "passed": all(
                count
                <= rules[
                    "max_newly_missing_player_frames_for_each_of_root_heading_mesh"
                ]
                for count in missing.values()
            )
            and speed <= rules["max_new_speed_rejected_player_frames"]
            and len(losses) <= rules["max_baseline_converged_intervals_lost"],
        }
    return result


def heading_gate(
    score: dict[str, Any], label: str, base: str, plan: dict[str, Any]
) -> dict[str, Any]:
    row = score["nose_ears"]["conditions"][label]
    delta = row["delta"][base]["p95"]
    return {
        "heading_p95_delta_deg": delta,
        "heading_pass": delta is not None
        and delta <= plan["noninferiority"]["heading_p95_deg_increase"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bundle = PROTOCOL.parent
    code_commit = head()
    for revision in (MASK_MERGE, AMENDMENT_COMMIT):
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, code_commit], check=True
        )
    if subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            str(bundle),
            str(HEADING_CODE),
            str(MASK_DOC),
        ],
        text=True,
    ).strip():
        raise ValueError("Commit the validation code and protocol before scoring")
    plan, pinned = read_json(PROTOCOL), read_json(bundle / "input-receipt.json")
    names = selection_clips(plan, pinned)
    reports, _ = load_reports(args.run, plan, pinned, names)
    selection = solver_selection(plan, names)
    if selection != read_json(bundle / "s1-orientation/solver-selection.json"):
        raise ValueError("The 65-clip solver selection changed")
    (solver,) = selection["first_rank"]
    heading = score_validation(args.run, args.benchmark, pinned)
    archived_phase1 = {
        label: read_json(bundle / f"phase1/validation/{label}.json")
        for label in ("B0", "B1", "B2", "R1", "R2", "S1", "S2", "S3")
    }
    s0_quality = non_heading_gates(archived_phase1, plan)
    stage1_keys = {
        "B0": "S0_B0",
        "B1": "S0_B1",
        "B2": "S0_B2",
        "R1": "S0_R1",
        "R2": "S0_R2",
        "S1": "S1_B0_phase1",
        "S2": "S2_B0",
        "S3": "S3_B0",
    }
    for label, variant in stage1_keys.items():
        s0_quality[label].update(heading_gate(heading, variant, BASELINES[0], plan))
    solver_pass = all(s0_quality[solver][gate] for gate in GATES)
    non_heading_s1 = read_json(bundle / "s1-orientation/results.json")[
        "before_heading_validation_gates"
    ]
    eligibility = orientation_eligibility(reports, plan)
    validation_r = {}
    rank = {}
    for label, cohort in eligibility.items():
        gates = {
            **non_heading_s1[label],
            **heading_gate(heading, f"S1_{label}", BASELINES[1], plan),
        }
        failed = [
            gate for gate in (*GATES, "unsupported_acute_pass") if not gates[gate]
        ]
        validation_r[label] = {
            "validation": gates,
            "eligible_without_65_clip_amendment": not failed,
            "failed_validation_gates": failed,
        }
        if not failed and cohort["passed"]:
            summary = read_json(bundle / "s1-orientation/validation.json")[label]
            rank[label] = (
                summary["abrupt_categories"]["unsupported"]["all"],
                heading["nose_ears"]["conditions"][f"S1_{label}"]["p95"],
                summary["solver_effort"]["work_totals"]["residual_values"],
                plan["orientation"][label]["orientation_weight"],
            )
    chosen = {
        "solver": solver if solver_pass else "S0",
        "orientation": min(rank, key=lambda label: rank[label]) if rank else "B0",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    heading_path = args.output / "validation-heading.json"
    write_json(heading_path, heading)
    write_json(
        args.output / "decision.json",
        {
            "validated_code_commit": code_commit,
            "protocol_amendment_commit": AMENDMENT_COMMIT,
            "protocol_sha256": dual_sha256(PROTOCOL),
            "validation_heading_sha256": dual_sha256(heading_path),
            "validation_clips": plan["validation"],
            "test_clips": plan["test"],
            "test_cases_in_order": list(test_cases(plan)),
            "solver_rank_first": solver,
            "solver_validation_pass": solver_pass,
            "phase1_validation_gates": s0_quality,
            "orientation_65_clip_eligibility": eligibility,
            "orientation_s1_validation": validation_r,
            "selected": chosen,
        },
    )
    print(
        f"Frozen selection: {chosen}. Validation only, {len(names)} non-test clips in the eligibility check."
    )


if __name__ == "__main__":
    main()
