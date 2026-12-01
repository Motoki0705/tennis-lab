"""Score fit rotations on the fixed observation-only heading masks."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from fixed_inputs import PROTOCOL, read_json
from measure import INPUT_COLUMNS, Trace, input_signature

from src.tennis_scene.evaluation.body_placement.heading import (
    FaceRule,
    heading_difference_rad,
    heading_reference_columns,
    physical_heading_rad,
    player_frame_keys,
)
from src.tennis_scene.evaluation.body_placement.metrics import distribution
from src.tennis_scene.evaluation.body_placement.replay import open_placement_clip
from src.utils.checksum import dual_sha256

BASELINES = ("S0_B0", "S1_B0")
MASK_COMMIT = "08bff9311183555ade7423b68dea5984672f63fe"
MASK_MERGE = "5d7932225e3406ab3aa8b82aedba604483d81c2b"
MASK_DOC = Path("src/tennis_scene/evaluation/body_placement/README.md")
HEADING_CODE = MASK_DOC.with_name("heading.py")
RULES = {"nose_ears": FaceRule.NOSE_EARS, "d0": FaceRule.NOSE_EARS_OR_EYES}
TRACE_COLUMNS = (
    *INPUT_COLUMNS,
    "frame_ambiguous",
    "id_ambiguous",
    "root_valid",
    "final_root_body_to_court",
)


def load_trace(folder: Path, label: str, report: dict[str, Any]) -> Trace:
    relative = f"{label}/stages.npz"
    path = folder / relative
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != report["files_sha256"][relative]:
        raise ValueError(f"Stage trace checksum changed in {path}")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        trace = {name: archive[name] for name in TRACE_COLUMNS}
    if input_signature(trace) != report["cases"][label]["input_arrays_sha256"]:
        raise ValueError(f"Fixed replay input checksum changed in {path}")
    return trace


def clip_scores(
    columns: Trace, headings: dict[str, np.ndarray]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    eligible = columns["heading_score_mask"]
    reference = columns["reference_heading_rad"]
    scored = {name: eligible & np.isfinite(angles) for name, angles in headings.items()}
    common = np.logical_and.reduce(tuple(scored.values()))
    errors = {
        name: np.abs(
            np.rad2deg(heading_difference_rad(angles[common], reference[common]))
        )
        for name, angles in headings.items()
    }
    return {
        "eligible_rows": int(eligible.sum()),
        "common_rows": int(common.sum()),
        "score_mask_sha256": hashlib.sha256(eligible.tobytes()).hexdigest(),
        "common_mask_sha256": hashlib.sha256(common.tobytes()).hexdigest(),
        "coverage": {
            name: {
                "scored_rows": int(mask.sum()),
                "paired_coverage": {
                    base: {
                        "recovered_rows": int((mask & ~scored[base]).sum()),
                        "new_missing_rows": int((scored[base] & ~mask).sum()),
                    }
                    for base in BASELINES
                },
            }
            for name, mask in scored.items()
        },
    }, errors


def error_stats(sample: np.ndarray) -> dict[str, Any]:
    return {**distribution(sample), "over_90_deg": int((sample > 90.0).sum())}


def pool_scores(
    clips: dict[str, dict[str, Any]], errors: dict[str, list[np.ndarray]]
) -> dict[str, Any]:
    stats = {
        name: error_stats(np.concatenate(values)) for name, values in errors.items()
    }
    for name, row in stats.items():
        row["scored_rows"] = sum(
            clip["coverage"][name]["scored_rows"] for clip in clips.values()
        )
        row["delta"] = {
            base: {
                key: row[key] - stats[base][key] if row[key] is not None else None
                for key in ("median", "p95", "over_90_deg")
            }
            for base in BASELINES
        }
    return {
        "eligible_rows": sum(clip["eligible_rows"] for clip in clips.values()),
        "common_rows": sum(clip["common_rows"] for clip in clips.values()),
        "conditions": stats,
        "clips": clips,
    }


def score_cohort(
    names: list[str],
    cases: dict[str, tuple[Path, str]],
    report_shas: dict[Path, dict[str, str]],
    pinned: dict[str, Any],
    benchmark: Path,
) -> dict[str, Any]:
    cohorts: dict[str, dict[str, Any]] = {rule: {} for rule in RULES}
    errors: dict[str, dict[str, list[np.ndarray]]] = {
        rule: {case: [] for case in cases} for rule in RULES
    }
    for name in names:
        rec = pinned["clips"][name]
        scene = rec["scene"]
        clip = open_placement_clip(
            benchmark / scene["path"], scene_sha256=scene["sha256"]
        )
        reports = {
            root: read_json(root / name / "report.json", digests[name])
            for root, digests in report_shas.items()
        }
        for report in reports.values():
            if (
                report["clip"] != name
                or report["scene_sha256"] != scene["sha256"]
                or report["person_component_sha256"] != rec["person_component_sha256"]
            ):
                raise ValueError(
                    f"Replay report for {name} does not match the pinned scene"
                )
        base_root, base_label = cases[BASELINES[0]]
        base_report = reports[base_root]
        base = load_trace(base_root / name, base_label, base_report)
        keys = player_frame_keys(base)
        reference = {
            rule: heading_reference_columns(base, clip.cameras, face_rule=face_rule)
            for rule, face_rule in RULES.items()
        }
        headings: dict[str, np.ndarray] = {}
        for label, (root, variant) in cases.items():
            report = reports[root]
            trace = (
                base
                if label == BASELINES[0]
                else load_trace(root / name, variant, report)
            )
            if (
                report["cases"][variant]["input_arrays_sha256"]
                != base_report["cases"][base_label]["input_arrays_sha256"]
            ):
                raise ValueError(f"Scoring inputs changed in {name} {label}")
            np.testing.assert_array_equal(
                player_frame_keys(trace), keys, err_msg=f"{name} {label}"
            )
            for column in ("frame_ambiguous", "id_ambiguous"):
                np.testing.assert_array_equal(
                    trace[column], base[column], err_msg=f"{name} {label} {column}"
                )
            headings[label] = physical_heading_rad(
                trace["final_root_body_to_court"], trace["root_valid"]
            )
        for rule in RULES:
            clip_result, samples = clip_scores(reference[rule], headings)
            cohorts[rule][name] = clip_result
            for label, values in samples.items():
                errors[rule][label].append(values)
    return {
        "mask_protocol_commit": MASK_COMMIT,
        "mask_merge_commit": MASK_MERGE,
        "heading_code_sha256": dual_sha256(HEADING_CODE),
        "mask_document_sha256": dual_sha256(MASK_DOC),
        "conditions": {name: label for name, (_, label) in cases.items()},
        **{rule: pool_scores(cohorts[rule], errors[rule]) for rule in RULES},
    }


def validation_cases(run: Path) -> dict[str, tuple[Path, str]]:
    phase1 = run / "replay"
    s1 = run / "s1-orientation"
    return {
        "S0_B0": (phase1, "S0"),
        **{f"S0_{label}": (phase1, label) for label in ("B1", "B2", "R1", "R2")},
        "S1_B0_phase1": (phase1, "S1"),
        **{f"{label}_B0": (phase1, label) for label in ("S2", "S3")},
        "S1_B0": (s1, "B0"),
        **{f"S1_{label}": (s1, label) for label in ("R1", "R2")},
    }


def score_validation(
    run: Path, benchmark: Path, pinned: dict[str, Any]
) -> dict[str, Any]:
    archive = PROTOCOL.parent
    plan = read_json(PROTOCOL)
    phase1 = read_json(archive / "phase1/phase1-replay.json")
    s1 = read_json(archive / "s1-orientation/replay.json")
    if dual_sha256(benchmark / "manifest.json") != plan["manifest_sha256"]:
        raise ValueError("Validation requires the pinned v5 manifest")
    result = score_cohort(
        plan["validation"],
        validation_cases(run),
        {
            run / "replay": phase1["clip_reports_sha256"],
            run / "s1-orientation": s1["clip_reports_sha256"],
        },
        pinned,
        benchmark,
    )
    # Cross-check the independently evaluated observation mask on these four clips.
    reference = read_json(
        archive.parent / "run-meiji-heading-reference/validation.json"
    )
    if reference["mask_commit"] != MASK_COMMIT:
        raise ValueError("The archived heading mask uses a different specification")
    for name in plan["validation"]:
        item = reference["per_clip"][f"video_000/{name}"]
        if item["scene_sha256"] != pinned["clips"][name]["scene"]["sha256"]:
            raise ValueError(
                f"The independent heading reference used a different scene in {name}"
            )
        for rule in RULES:
            if result[rule]["clips"][name]["eligible_rows"] != item[rule]["score_mask"]:
                raise ValueError(
                    f"The {rule} heading mask differs from #2871 in {name}"
                )
    return result
