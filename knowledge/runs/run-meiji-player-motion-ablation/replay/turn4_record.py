"""Apply confidence-interval upper bounds to the frozen validation results."""

from copy import deepcopy
from pathlib import Path

from compare_validation import sha256
from turn2_validation import read
from turn3_eval.rules import COMMON_UPPER
from turn3_validation import specifications

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.player_motion_refinement.validation import (
    verify_validation_record,
)
from src.utils.io import json_value, write_json_atomic

ROOT = Path(__file__).resolve().parent
TURN3_SUMMARY = "47647f1711f761c7671beef00252ffb60b5ec468c25deb03069aff723b2b3814"
TURN3_DRAFT = "7de2e34e8958a831681ee3ea2b204b846ddab620999d7e4b127b2de0009c17c8"
TURN3_EVIDENCE = "33f52f5c59376519c86cdceab716c0d68a98e36668461733525f8fd075c0a6a9"
NAMES = ("E1", "E2", "E4", "E5", "E6")
UPPER_KEYS = {
    "heading_median_increase_max_deg": "heading_median_paired_delta_ci95_upper_max_deg",
    "heading_p95_increase_max_deg": "heading_p95_paired_delta_ci95_upper_max_deg",
    "fixed_reprojection_p95_increase_max_px": (
        "fixed_reprojection_p95_paired_delta_ci95_upper_max_px"
    ),
    "turn_abs_peak_lag_p95_increase_max_native_frames": (
        "turn_abs_peak_lag_p95_paired_delta_ci95_upper_max_native_frames"
    ),
    "turn_amplitude_ratio_p10_decrease_max": (
        "turn_amplitude_ratio_p10_loss_paired_delta_ci95_upper_max"
    ),
    "turn_lost_events_max": "turn_lost_events_paired_delta_ci95_upper_max",
    "turn_new_direction_reversals_max": (
        "turn_new_direction_reversals_paired_delta_ci95_upper_max"
    ),
    "new_missing_fixed_points_max": (
        "new_missing_fixed_points_paired_delta_ci95_upper_max"
    ),
    "C2_boundary_velocity_jump_p95_increase_max_m_s": (
        "C2_boundary_velocity_jump_p95_paired_delta_ci95_upper_max_m_s"
    ),
}
PREDICATES = (
    "Common noninferiority and C2 boundary velocity compare the upper endpoint "
    "of the paired two-sided 95% interval against the stated limit, inclusively. "
    "A primary improvement requires either paired upper endpoint strictly below "
    "zero. C coverage requires the paired lower endpoint strictly above zero; "
    "same-frame rejected-candidate residual upper bounds are at most 1 px. "
    "Forbidden events and actual measured maximum future access must meet their "
    "hard limits. E6 is the factorial cell; its formal checks are common "
    "noninferiority and maximum future access."
)


def ci_gate(check):
    stat = check["stats"]
    endpoint = stat["paired_delta_ci95"][1]
    return {
        **check,
        "paired_ci95_upper_used": endpoint,
        "pass": endpoint <= check["upper"],
    }


def update_decisions(source):
    rules = deepcopy(source["rules"])
    for name in NAMES:
        outcome = rules["conditions"][name]
        if {
            k: check["upper"] for k, check in outcome["common"].items()
        } != COMMON_UPPER:
            raise ValueError(f"Common thresholds changed for {name}")
        outcome["common"] = {
            key: ci_gate(check) for key, check in outcome["common"].items()
        }
        common_pass = all(c["pass"] for c in outcome["common"].values())
        outcome["noninferiority_pass"] = common_pass
        applicable_pass = common_pass and outcome["future"]["pass"]
        if name in ("E1", "E2", "E6"):
            scores = source["conditions"][name]
            outcome["primary"] = {
                key: {
                    "stats": stats,
                    "paired_ci95_upper_used": stats["paired_delta_ci95"][1],
                    "pass": stats["paired_delta_ci95"][1] < 0,
                }
                for key, stats in (
                    ("severe_135_frames", scores["severe_common"]["135"]["frames"]),
                    ("heading_p95_deg", scores["common"]["heading_p95_deg"]),
                )
            }
            outcome["any_primary_improved"] = any(
                check["pass"] for check in outcome["primary"].values()
            )
        if name in ("E1", "E2"):
            applicable_pass &= outcome["any_primary_improved"]
        if name in ("E4", "E5"):
            applicable_pass &= outcome["coverage"]["pass"] and all(
                check["pass"]
                for group in ("fill", "paired_reprojection")
                for check in outcome[group].values()
            )
        if name == "E6":
            coverage = source["conditions"][name]["mesh_coverage_pct"]
            outcome["coverage_diagnostic"] = {
                "stats": coverage,
                "pass": coverage["paired_delta_ci95"][0] > 0,
            }
            outcome["scope"] = "factorial comparison"
        outcome["pass"] = applicable_pass
    for row in rules["E5_vs_E4"].values():
        row["boundary_velocity"] = ci_gate(row["boundary_velocity"])
    selection = rules["conditions"]
    a = [name for name in ("E1", "E2") if selection[name]["pass"]]
    rules["A_candidate"] = (a or ["E0"])[0] if len(a) <= 1 else a
    c2_gate = all(
        row["root_pass"] and row["boundary_velocity"]["pass"]
        for row in rules["E5_vs_E4"].values()
    )
    rules["C2_selection_criterion"] = c2_gate
    rules["C_candidate"] = (
        "E5"
        if selection["E5"]["pass"] and c2_gate
        else "E4"
        if selection["E4"]["pass"]
        else "E0"
    )
    return rules


def archive(root, name, expected):
    current = root / f"{name}.json"
    archived = root / f"{name}-turn3.json"
    if not archived.exists():
        if sha256(current) != expected:
            raise ValueError(f"Cannot archive changed input {current}")
        archived.write_bytes(current.read_bytes())
    return read(archived, expected)


def main():
    draft = archive(ROOT, "validation-record-draft", TURN3_DRAFT)
    evidence = archive(ROOT, "validation-record-draft-evidence", TURN3_EVIDENCE)
    summary = read(ROOT / "turn3-validation-summary.json", TURN3_SUMMARY)
    if summary["split"] != "val":
        raise ValueError("Decisions must use frozen validation metrics")
    verdicts = update_decisions(summary)
    decision_path = ROOT / "turn4-validation-decisions.json"
    write_json_atomic(
        decision_path,
        {
            "split": "val",
            "source_summary_sha256": TURN3_SUMMARY,
            "predicate": PREDICATES,
            "rules": verdicts,
        },
    )
    draft["adoption_thresholds"] = {
        UPPER_KEYS.get(k, k): v for k, v in draft["adoption_thresholds"].items()
    }
    result = ROOT / "validation-record-draft.json"
    settings = draft["settings"]
    expected = {
        **settings,
        "configurations": json_value(specifications()),
        "code_sha256": document_digest(source_digests(Path("src"))),
        "evaluation_manifest_sha256": sha256(ROOT / "evaluation-manifest.json"),
    }
    if expected != settings:
        raise ValueError(
            "Current comparison configuration differs from the frozen draft"
        )
    write_json_atomic(result, draft)
    checksum = sha256(result)
    verification = verify_validation_record(result, checksum, expected)
    incompatible = deepcopy(expected)
    incompatible["configurations"]["E6"]["gp"]["context_frames_per_side"] += 1
    try:
        verify_validation_record(result, checksum, incompatible)
    except ValueError as error:
        if "settings differ" not in str(error):
            raise
    else:
        raise ValueError("CLI unexpectedly accepted an incompatible configuration")

    evidence.update(
        {
            "draft_sha256": checksum,
            "cli_verification": verification,
            "predicates": PREDICATES,
            "validation_decisions_relative_path": decision_path.name,
            "validation_decisions_sha256": sha256(decision_path),
            "status": "thresholds fixed for validation; awaiting reference merge parity and parent preregistration",
        }
    )
    evidence["evaluation_sources_sha256"][Path(__file__).name] = sha256(Path(__file__))
    sidecar = ROOT / "validation-record-draft-evidence.json"
    write_json_atomic(sidecar, evidence)
    for name in NAMES:
        item = verdicts["conditions"][name]
        failed = [key for key, check in item["common"].items() if not check["pass"]]
        print(name, item["pass"], "failed_common", failed)
    print("A", verdicts["A_candidate"], "C", verdicts["C_candidate"])
    print(
        "record", checksum, "evidence", sha256(sidecar), "CLI", verification["status"]
    )


if __name__ == "__main__":
    main()
