"""Verify the completed batches and export compact evidence without rescoring."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

OBSERVED_SPLITS = {"train": 47, "val": 11, "test": 11}
REMOVED_FIELDS = {
    "service_order": {"match.position.first_server", "match.first_players"},
    "end_changes": {"match.team_a_end"},
    "game_boundary": {"match.position.count.points"},
}
METRICS = (
    "correct",
    "decided",
    "eligible",
    "included",
    "accuracy",
    "coverage",
    "wrong",
    "false_confirmation_rate",
)


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def read_reports(
    root: Path, phase: str, selection: dict[str, Any]
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    raw = (root / "batch.json").read_bytes()
    batch = json.loads(raw)
    if (
        batch["scope"] != phase
        or batch["plan_commit"] != selection["plan_commit"]
        or batch["sources"] != selection["sources"]
        or batch["weights"] != selection["weights"]
        or batch["player_inputs"] != selection["player_inputs"]
        or batch["conditions"].keys() != selection["conditions"].keys()
    ):
        raise ValueError(f"{phase}: batch and fixed selection differ")
    splits = OBSERVED_SPLITS if phase == "final" else {"train": 47, "val": 11}
    reports = {}
    for name, fixed in selection["conditions"].items():
        raw_report = (root / f"{name}.json").read_bytes()
        receipt = batch["conditions"][name]
        if digest(raw_report) != receipt["sha256"]:
            raise ValueError(f"{phase}: report {name} differs from its receipt")
        report = json.loads(raw_report)
        if (
            report["scope"] != phase
            or report["source_head"] != batch["head"]
            or report["input_sha256"] != fixed["input_sha256"]
            or report["condition"] != fixed["configuration"]
        ):
            raise ValueError(
                f"{phase}: report {name} does not match the measured settings"
            )
        for section in ("baseline", "forward", "connected"):
            method = report[section]
            if method["groups"].keys() != {"overall", *splits.keys()}:
                raise ValueError(f"{phase}: unexpected split in {name}/{section}")
            if any(
                method["groups"][split]["clips"] != count
                for split, count in splits.items()
            ):
                raise ValueError(
                    f"{phase}: reference population differs in {name}/{section}"
                )
        if phase == "final":
            audit = report["reference_audit"]
            if {key: audit[key] for key in selection["reference_pins"]} != selection[
                "reference_pins"
            ]:
                raise ValueError(f"{name}: reference file digests differ")
        elif (
            "reference_audit" in report
            or "whole_score_path_included" in report["connected"]
        ):
            raise ValueError(
                f"{name}: development includes a whole-match reference result"
            )
        reports[name] = report
    return raw, batch, reports


def write_csv(
    path: Path, fields: Iterable[str], rows: Iterable[Iterable[object]]
) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def facts(reports: dict[str, Any]) -> Iterable[tuple[object, ...]]:
    for condition, report in reports.items():
        for split, group in report["connected"]["groups"].items():
            fields = {
                **group["facts"],
                **{
                    f"serve.{key}": fact
                    for key, fact in group["serve_attempts"].items()
                },
            }
            fields["terminal_cause.high_confidence"] = group[
                "high_confidence_terminal_cause"
            ]
            for source, fact in group["terminal_cause_by_provenance"].items():
                fields[f"terminal_cause.{source}"] = fact
            for name, metric in sorted(fields.items()):
                yield condition, split, name, *(metric[key] for key in METRICS)


def points(reports: dict[str, Any]) -> Iterable[tuple[object, ...]]:
    for condition, report in reports.items():
        for local, forward, joint in zip(
            *(
                report[method]["rows"]
                for method in ("baseline", "forward", "connected")
            ),
            strict=True,
        ):
            clip_id = joint["clip_id"]
            if local["clip_id"] != clip_id or forward["clip_id"] != clip_id:
                raise ValueError(f"{condition}: methods disagree on the clip key")
            yield (
                condition,
                joint["split"],
                clip_id,
                local["winner_side_held"],
                forward["winner_side_held"],
                joint["winner_side_correct"],
                joint["score_after_candidates"],
                joint["scored_transition_candidates"],
                joint["score_after_included"],
                joint["scored_transition_included"],
                joint["matched_game_end"],
                joint["reference_game_end"],
            )


def match_metrics(reports: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    for condition, report in reports.items():
        joint = report["connected"]
        groups = {}
        for split, group in joint["groups"].items():
            candidates = [
                point for point in joint["rows"] if split in ("overall", point["split"])
            ]
            correct_winners = {
                point["clip_id"] for point in candidates if point["winner_side_correct"]
            }
            counts = {}
            for key in ("score_after_candidates", "scored_transition_candidates"):
                values = [point[key] for point in candidates]
                counts[key] = {
                    "median": median(values),
                    "maximum": max(values),
                    "empty": values.count(0),
                }
            groups[split] = {
                **{
                    key: group[key]
                    for key in (
                        "point_detection",
                        "game_boundaries",
                        "serve_detections",
                        "ledger",
                    )
                },
                **counts,
                **{
                    f"{method}_winner_recoveries": sum(
                        row["winner_side_held"] and row["clip_id"] in correct_winners
                        for row in report[section]["rows"]
                    )
                    for method, section in (
                        ("local", "baseline"),
                        ("forward", "forward"),
                    )
                },
            }
        rows[condition] = {
            "groups": groups,
            "whole_score_path_included": joint["whole_score_path_included"],
            "minimum_rejected_groups": report["graph"]["minimum_rejected_groups"],
            "diagnostic_only": report.get("diagnostic_only", False),
            "diagnostic_connections": len(report["diagnostic_connections"]),
        }
    return {
        "conditions": rows,
        "reference_audit": reports["wrists-auto"]["reference_audit"],
    }


def state_fields(state: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    return {
        path: item
        for key, value in state.items()
        for path, item in (
            state_fields(value, prefix + key + ".").items()
            if isinstance(value, dict)
            else ((prefix + key, value),)
        )
    }


def export_diagnostics(out: Path, reports: dict[str, Any]) -> None:
    states: dict[str, int] = {}
    fields: list[str] = []
    for condition, report in reports.items():
        if not report.get("diagnostic_only", False):
            continue
        constraint = report["condition"]["relaxed_constraint"]
        rows = []
        for join in report["diagnostic_connections"]:
            before = state_fields(join["previous_move_after"])
            after = state_fields(join["next_move_before"])
            changes = {key for key in before if before[key] != after[key]}
            if (
                not changes
                or changes - REMOVED_FIELDS[constraint]
                or join["constraint"] != constraint
            ):
                raise ValueError(f"{condition}: witness changes an active constraint")
            if not fields:
                fields = sorted(before)
            if set(fields) != before.keys() or before.keys() != after.keys():
                raise ValueError(f"{condition}: witness state layouts differ")
            ids = [
                states.setdefault(
                    json.dumps([state[key] for key in fields]), len(states)
                )
                for state in (before, after)
            ]
            rows.append((constraint, join["clip_id"], join["start_frame"], *ids))
        write_csv(
            out / f"{condition}.csv",
            (
                "constraint",
                "clip_id",
                "start_frame",
                "previous_move_after",
                "next_move_before",
            ),
            rows,
        )
    write_csv(
        out / "diagnostic-states.csv",
        ("state_id", *fields),
        (
            (
                index,
                *(
                    json.dumps(value, separators=(",", ":"))
                    for value in json.loads(data)
                ),
            )
            for data, index in states.items()
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "final", "selection", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    selected = args.selection.read_bytes()
    selection = json.loads(selected)
    raw_dev, dev, _ = read_reports(args.development, "development", selection)
    marker = (args.development / "test-start.json").read_bytes()
    test_start = json.loads(marker)
    raw_final, final, reports = read_reports(args.final, "final", selection)
    if (
        digest(raw_dev) != selection["development_batch_sha256"]
        or dev["head"] != selection["development_head"]
        or test_start != {"head": final["head"], "selection": digest(selected)}
    ):
        raise ValueError(
            "The measured batches differ from the committed selection and test start"
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "development.json").write_bytes(raw_dev)
    (out / "final.json").write_bytes(raw_final)
    (out / "test-start.json").write_bytes(marker)
    write_csv(
        out / "facts.csv", ("condition", "split", "fact", *METRICS), facts(reports)
    )
    write_csv(
        out / "points.csv",
        (
            "condition",
            "split",
            "clip_id",
            "local_winner_held",
            "forward_winner_held",
            "joint_winner_correct",
            "score_after_candidates",
            "transition_candidates",
            "score_after_included",
            "transition_included",
            "matched_game_end",
            "reference_game_end",
        ),
        points(reports),
    )
    (out / "metrics.json").write_text(
        json.dumps(match_metrics(reports), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    export_diagnostics(out, reports)


if __name__ == "__main__":
    main()
