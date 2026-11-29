"""Run the val search and perform one committed, fixed test evaluation."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from diagnose import opportunities, selection_traces, summarize_2d_pairs
from fixed_inputs import (
    BUNDLE,
    ROOT,
    FixedInputs,
    input_arguments,
    load_preparation,
    prepare_split,
)
from measure import (
    WIDTHS,
    costs,
    event_metrics,
    paired_metrics,
    pool_metrics,
    pooled_camera_loco,
    primary,
    score_method,
    scoring_inputs,
)
from predict import BASELINES, CONDITIONS, predict_method, variant

from src.tennis_scene.evaluation.ball3d.storage import read_json
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

PLAN_FILES = (
    "plan.json",
    "fixed_inputs.py",
    "predict.py",
    "measure.py",
    "diagnose.py",
    "compare.py",
)
SELECTION_FILE = BUNDLE / "selection.json"


def now() -> str:
    return datetime.now(UTC).isoformat()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def code_identity(commit: str) -> dict[str, Any]:
    files = {}
    for name in PLAN_FILES:
        path = BUNDLE / name
        relative = str(path.relative_to(ROOT))
        if git("hash-object", relative) != git("rev-parse", f"{commit}:{relative}"):
            raise ValueError(
                f"Experiment file differs from the committed revision: {name}"
            )
        files[name] = dual_sha256(path)
    if git("status", "--porcelain", "--", "src"):
        raise ValueError("Production code must match the committed snapshot")
    return {"file_sha256": files, "src_tree": git("rev-parse", f"{commit}:src")}


def quality_terms(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    row = metrics["all_frames"]
    return (
        row["readouts_2d"]["selected"]["f1"],
        row["loco"]["coverage"],
        1 - row["loco"]["failure_rate"],
    )


def event_harm(
    metrics: Mapping[str, Any], current: Mapping[str, Any]
) -> dict[str, float]:
    result = {}
    for scope in ("shot", "bounce", "net"):
        a, b = current[scope], metrics[scope]
        lhs, rhs = a["readouts_2d"]["selected"], b["readouts_2d"]["selected"]
        for key, base, other in (
            ("f1", lhs["f1"], rhs["f1"]),
            (
                "missing",
                -lhs["present_missing_rate"]
                if lhs["present_missing_rate"] is not None
                else None,
                -rhs["present_missing_rate"]
                if rhs["present_missing_rate"] is not None
                else None,
            ),
            ("loco_coverage", a["loco"]["coverage"], b["loco"]["coverage"]),
            (
                "loco_success",
                1 - a["loco"]["failure_rate"]
                if a["loco"]["failure_rate"] is not None
                else None,
                1 - b["loco"]["failure_rate"]
                if b["loco"]["failure_rate"] is not None
                else None,
            ),
        ):
            if (base is None) != (other is None):
                raise ValueError("Event degradation needs paired reference support")
            if base is not None and other is not None:
                result[f"{scope}.{key}"] = base - other
    return result


def assess(
    metrics: Mapping[str, Any], current: Mapping[str, Any], rules: Mapping[str, Any]
) -> dict[str, Any]:
    terms = quality_terms(metrics)
    gain = [b - a for a, b in zip(quality_terms(current), terms, strict=True)]
    harm = event_harm(metrics, current)
    excess = max(
        0.0, max(harm.values(), default=0.0) - rules["event_tolerance_absolute"]
    )
    return {
        "global_quality": sum(terms) / len(terms),
        "global_gains_f1_coverage_success": gain,
        "event_harm_by_metric": harm,
        "event_excess": excess,
        "passes_recommendation": excess == 0
        and min(gain) >= 0
        and max(gain) >= rules["minimum_useful_gain_absolute"],
    }


def family_choice(rows: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> str:
    """A shared setting wins on the worst event harm across both candidate counts."""
    return min(
        rows,
        key=lambda row: (
            max(row[1]["event_excess"], row[2]["event_excess"]),
            -(row[1]["global_quality"] + row[2]["global_quality"]) / 2,
        ),
    )[0]


def recommend(assessments: Mapping[str, dict[str, Any]]) -> str:
    passing = [
        name for name in CONDITIONS[2:] if assessments[name]["passes_recommendation"]
    ]
    return (
        max(passing, key=lambda name: assessments[name]["global_quality"])
        if passing
        else "C"
    )


def predict_batch(
    fixed: FixedInputs,
    prepared: Path,
    manifest: dict[str, Any],
    results: Path,
    configs: dict[str, tuple[str, dict[str, Any]]],
    commit: str,
    split: str,
    workers: int,
) -> None:
    context = multiprocessing.get_context("fork")
    clips = fixed.members(split)
    settings = list(configs.items())
    for start in range(0, len(settings), workers):
        group = settings[start : start + workers]
        processes = [
            context.Process(
                name=tag,
                target=predict_method,
                args=(
                    fixed,
                    prepared,
                    manifest,
                    results / tag,
                    name,
                    config,
                    commit,
                    clips,
                ),
            )
            for tag, (name, config) in group
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        failed = {
            process.name: process.exitcode
            for process in processes
            if process.exitcode != 0
        }
        if failed:
            raise RuntimeError(f"Fixed prediction workers failed: {failed}")


def complete_metrics(
    fixed: FixedInputs,
    split: str,
    stage: Path,
    prepared: Path,
    manifest: dict[str, Any],
    tags: dict[str, str],
    recommended: str,
    score_inputs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    methods, by_method, receipts = {}, {}, {}
    dirs = {name: stage / "predictions" / tags[name] for name in CONDITIONS}
    for name, path in dirs.items():
        receipt, scores = score_method(fixed, path, score_inputs)
        receipts[name], by_method[name] = receipt, scores
        methods[name] = {
            "config": receipt["config"],
            "prediction_sha256": dual_sha256(path / "predictions.json"),
            "metrics": {
                ref: pool_metrics(fixed, split, by_width)
                for ref, by_width in scores.items()
            },
            "loco_by_camera": {
                ref: pooled_camera_loco(by_width[10])
                for ref, by_width in scores.items()
            },
            "rule_events": event_metrics(receipt, score_inputs),
            "cost": costs(receipt),
            "selection": {
                ref: selection_traces(path, receipt, by_width[10])
                for ref, by_width in scores.items()
            },
        }
        print(f"Scored {split} {name} with both references at {WIDTHS}", flush=True)
    reports = {
        "split": split,
        "methods": methods,
        "pairs": paired_metrics(fixed, split, by_method),
        "paired_2d": summarize_2d_pairs(by_method),
    }
    if split == "val":
        reports["conditional_additions"] = opportunities(
            fixed, prepared, manifest, dirs, receipts, by_method, recommended
        )
    return reports, receipts


def do_val(
    fixed: FixedInputs,
    output: Path,
    commit: str,
    identity: dict[str, Any],
    workers: int,
) -> None:
    if tuple(fixed.plan["fhd_match_px"]) != WIDTHS:
        raise ValueError("The implementation and declared score widths disagree")
    prepared = output / "prepared/val"
    manifest = load_preparation(fixed, prepared, "val")
    stage = output / "val"
    stage.mkdir(parents=True, exist_ok=False)
    start = now()
    rules = fixed.plan["selection"]
    configs = {name: (name, variant(fixed, name, {})) for name in BASELINES}
    variants = fixed.plan["family_variants"]
    for family in ("W", "G"):
        if not 1 <= len(variants[family]) <= 6:
            raise ValueError(
                "Search at most six alternative settings per candidate family"
            )
        for spec in variants[family]:
            for k in (1, 8):
                condition = f"{family}{k}"
                tag = f"{condition}-{spec['id']}"
                if tag in configs:
                    raise ValueError(f"Duplicate exploration setting: {tag}")
                configs[tag] = (condition, variant(fixed, condition, spec["overrides"]))
    predict_batch(
        fixed,
        prepared,
        manifest,
        stage / "predictions",
        configs,
        commit,
        "val",
        workers,
    )
    inputs = scoring_inputs(fixed, prepared, manifest, fixed.members("val"))
    history = {}
    for tag in configs:
        path = stage / "predictions" / tag
        receipt, scores = score_method(fixed, path, inputs, widths=(10,))
        history[tag] = {
            "config": configs[tag][1],
            "external_observed": primary(fixed, "val", scores["external"][10]),
            "audit_observed": primary(fixed, "val", scores["audit"][10]),
            "cost": costs(receipt),
            "prediction_sha256": dual_sha256(path / "predictions.json"),
        }
    current = history["C"]["external_observed"]
    for row in history.values():
        row["decision_metrics"] = assess(row["external_observed"], current, rules)
    family_settings = {
        family: family_choice(
            [
                (
                    spec["id"],
                    history[f"{family}1-{spec['id']}"]["decision_metrics"],
                    history[f"{family}8-{spec['id']}"]["decision_metrics"],
                )
                for spec in variants[family]
            ]
        )
        for family in ("W", "G")
    }
    tags = {
        name: name if name in BASELINES else f"{name}-{family_settings[name[0]]}"
        for name in CONDITIONS[:-1]
    }
    tags["G8-cont"] = "G8-cont"
    cont = {
        **configs[tags["G8"]][1],
        "settings": {**configs[tags["G8"]][1]["settings"], "enable_turns": False},
    }
    configs["G8-cont"] = ("G8-cont", cont)
    predict_batch(
        fixed,
        prepared,
        manifest,
        stage / "predictions",
        {"G8-cont": configs["G8-cont"]},
        commit,
        "val",
        workers,
    )
    cont_dir = stage / "predictions/G8-cont"
    receipt, scores = score_method(fixed, cont_dir, inputs, widths=(10,))
    main = primary(fixed, "val", scores["external"][10])
    history["G8-cont"] = {
        "config": cont,
        "external_observed": main,
        "audit_observed": primary(fixed, "val", scores["audit"][10]),
        "cost": costs(receipt),
        "prediction_sha256": dual_sha256(cont_dir / "predictions.json"),
        "decision_metrics": assess(main, current, rules),
    }
    assessments = {name: history[tags[name]]["decision_metrics"] for name in CONDITIONS}
    winner = recommend(assessments)
    report, _ = complete_metrics(
        fixed, "val", stage, prepared, manifest, tags, winner, inputs
    )
    write_json_atomic(stage / "metrics.json", report)
    write_json_atomic(stage / "search.json", history)
    frozen = {
        "schema": "meiji4_ball_selector_choice.v1",
        "started_at_utc": start,
        "val_completed_at_utc": now(),
        "val_code_commit": commit,
        "code": identity,
        "val_preparation_sha256": dual_sha256(prepared / "manifest.json"),
        "val_metrics_sha256": dual_sha256(stage / "metrics.json"),
        "val_search_sha256": dual_sha256(stage / "search.json"),
        "plan_sha256": dual_sha256(BUNDLE / "plan.json"),
        "rules": rules,
        "family_settings": family_settings,
        "prediction_tags": tags,
        "conditions": {name: configs[tags[name]][1] for name in CONDITIONS},
        "recommendation": winner,
        "val_decision_metrics": assessments,
    }
    write_json_atomic(stage / "selection-candidate.json", frozen)
    print(
        f"Val complete; K-pair settings {family_settings}; recommendation {winner}",
        flush=True,
    )


def load_selection(
    output: Path, commit: str, identity: dict[str, Any]
) -> tuple[dict[str, Any], str, str]:
    relative = str(SELECTION_FILE.relative_to(ROOT))
    selection_commit = git("log", "-1", "--format=%H", "--", relative)
    if not selection_commit or git("rev-parse", f"{commit}:{relative}") != git(
        "hash-object", relative
    ):
        raise ValueError("Commit the val selection before test")
    chosen: dict[str, Any] = read_json(SELECTION_FILE)
    if (
        chosen != read_json(output / "val/selection-candidate.json")
        or chosen["code"] != identity
    ):
        raise ValueError(
            "Committed test conditions must match the completed val choice and production code"
        )
    for file, key in (
        ("val/metrics.json", "val_metrics_sha256"),
        ("val/search.json", "val_search_sha256"),
        ("prepared/val/manifest.json", "val_preparation_sha256"),
    ):
        if dual_sha256(output / file) != chosen[key]:
            raise ValueError(
                f"Val evidence changed since the choice was committed: {file}"
            )
    committed_at = git("show", "-s", "--format=%cI", selection_commit)
    if datetime.fromisoformat(committed_at) < datetime.fromisoformat(
        chosen["val_completed_at_utc"]
    ).replace(microsecond=0):
        raise ValueError("Selection commit must follow the completed val run")
    return chosen, selection_commit, committed_at


def do_test(
    fixed: FixedInputs,
    output: Path,
    commit: str,
    identity: dict[str, Any],
    workers: int,
) -> None:
    frozen, selection_commit, committed_at = load_selection(output, commit, identity)
    stage = output / "test"
    stage.mkdir(parents=True, exist_ok=False)
    start = {
        "started_at_utc": now(),
        "code_commit": commit,
        "selection_commit": selection_commit,
        "selection_committed_at": committed_at,
        "selection_sha256": dual_sha256(SELECTION_FILE),
        "conditions": frozen["conditions"],
        "clip_ids": fixed.members("test"),
        "workers": workers,
    }
    with (stage / "started.json").open("x") as marker:
        json.dump(start, marker, indent=2, ensure_ascii=False, allow_nan=False)
    player_pins = load_preparation(fixed, output / "prepared/val", "val")["player_pins"]
    prepared = output / "prepared/test"
    manifest = prepare_split(fixed, prepared, "test", player_pins)
    configs = {name: (name, frozen["conditions"][name]) for name in CONDITIONS}
    predict_batch(
        fixed,
        prepared,
        manifest,
        stage / "predictions",
        configs,
        commit,
        "test",
        workers,
    )
    inputs = scoring_inputs(fixed, prepared, manifest, fixed.members("test"))
    report, _ = complete_metrics(
        fixed,
        "test",
        stage,
        prepared,
        manifest,
        {name: name for name in CONDITIONS},
        frozen["recommendation"],
        inputs,
    )
    write_json_atomic(stage / "metrics.json", report)
    write_json_atomic(
        stage / "completed.json",
        {
            **start,
            "completed_at_utc": now(),
            "test_metrics_sha256": dual_sha256(stage / "metrics.json"),
            "test_preparation_sha256": dual_sha256(prepared / "manifest.json"),
            "prediction_sha256": {
                name: report["methods"][name]["prediction_sha256"]
                for name in CONDITIONS
            },
        },
    )
    print("Fixed test complete: 7 configurations, 11 clips each", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument("stage", choices=("val", "test"))
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    commit = git("rev-parse", "HEAD")
    identity = code_identity(commit)
    fixed = FixedInputs(args.evidence_root, args.geometry_root, args.archived_clips)
    stage = do_val if args.stage == "val" else do_test
    stage(fixed, args.output.resolve(), commit, identity, args.workers)


if __name__ == "__main__":
    main()
