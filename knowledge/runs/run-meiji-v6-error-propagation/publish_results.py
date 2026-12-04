"""Collect the measured C22 results in small, readable run artifacts."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from PIL import Image

Row = dict[str, Any]
BOUNDARIES = ("observed", "oracle_clip")
DEVELOPMENT_SPLITS = ("development", "train", "val")
MEASURED = (
    "pixel_p90_fhd_px",
    "ball_position_p90_m",
    "reprojection_p90_px",
    "missing_2d_pct",
    "missing_3d_pct",
    "event_precision_pct",
    "event_recall_pct",
    "event_f1_pct",
    "event_offset_p90_ms",
)
POINT_FIELDS = ("winner", "cause", "score_after")


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def digest(value: Any) -> str:
    return sha256(
        json.dumps(
            value, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()


def write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )


def csv_table(path: Path, fieldnames: tuple[str, ...], rows: list[list[Any]]) -> None:
    if any(len(row) != len(fieldnames) for row in rows):
        raise ValueError(f"Table rows do not match the registered columns: {path.name}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fieldnames)
        writer.writerows(rows)


def decimal(value: float | None) -> str:
    return "" if value is None else format(value, ".8g")


def ratio(value: Row) -> str:
    return f"{value['numerator']}/{value['denominator']}"


def packed_checks(output: Path, name: str, rows: list[Row]) -> None:
    order = [(row["metric"], row["criterion"]) for row in rows[0]["checks"]]
    records = []
    for row in rows:
        keys = [(check["metric"], check["criterion"]) for check in row["checks"]]
        if keys != order:
            raise ValueError(f"Changed criterion vocabulary in {name}")
        checks = [
            f"{('N' if not check['applicable'] else check['status'][0].upper())}:"
            f"{decimal(check['value'])}:{check['support']}"
            for check in row["checks"]
        ]
        row_fields = [row[key] for key in ("label", "split", "boundary", "status")]
        records.append([*row_fields, *checks])
    csv_table(
        output / name,
        (
            "condition",
            "split",
            "boundary",
            "all_criteria",
            *(f"{key}/{measure}" for key, measure in order),
        ),
        records,
    )


def conditions(output: Path, rows: list[Row]) -> None:
    results, held, points = [], [], []
    rates = (
        "absolute_control",
        "absolute_trial",
        "common_control",
        "common_trial",
        "introduced_wrong",
        "coverage_relative",
        "coverage_absolute",
    )
    for row in rows:
        key = [row[k] for k in ("label", "boundary", "split")]
        measured, landing = row["measured"], row["landing_depth"]
        contacts = measured["events"]["all"]["counts"]
        results.append(
            [
                *key,
                row["status"],
                *(decimal(measured[name]) for name in MEASURED),
                contacts["tp"],
                contacts["fp"],
                contacts["fn"],
                ratio(landing["coverage_relative"]),
                ratio(landing["coverage_absolute_control"]),
                ratio(landing["coverage_absolute_trial"]),
                *(
                    measured[k]["numerator"] if measured[k] else ""
                    for k in ("missing_2d", "missing_3d")
                ),
            ]
        )
        for cohort, item in row["held_points"].items():
            held.append(
                [
                    *key,
                    cohort,
                    item["points"],
                    *(
                        "/".join(
                            str(item[f][k])
                            for k in ("confirmed", "correct", "wrong", "unscorable")
                        )
                        for f in POINT_FIELDS
                    ),
                ]
            )
        summaries = row["point_scores"]
        for field in POINT_FIELDS:
            summary = summaries[field]
            candidate_data = (
                summaries["after_candidates"]["trial"] if field == "score_after" else {}
            )
            by_cause = summary["cause_by_source"] if field == "cause" else {}
            points.append(
                [
                    *key,
                    field,
                    summary["reference"],
                    *(ratio(summary[r]) for r in rates),
                    summary["newly_confirmed_correct"],
                    summary["newly_confirmed_wrong"],
                    summary["lost_confirmations"],
                    summary["unaligned_confirmations"]["trial"],
                    summary["aligned_confirmation_without_reference"]["trial"],
                    *(
                        candidate_data.get(k, "")
                        for k in (
                            "scorable",
                            "contains_reference",
                            "singleton",
                            "singleton_correct",
                            "singleton_wrong",
                        )
                    ),
                    *(
                        ratio(by_cause[k]["absolute_trial"]) if k in by_cause else ""
                        for k in (
                            "ai_draft",
                            "human_corrected",
                            "human_reviewed",
                        )
                    ),
                ]
            )
    key_columns = ("condition", "boundary", "split")
    csv_table(
        output / "condition-results.csv",
        (
            *key_columns,
            "all_criteria",
            *MEASURED,
            "contact_tp",
            "contact_fp",
            "contact_fn",
            "landing_retained",
            "landing_control",
            "landing_trial",
            "lost_pixels",
            "lost_3d_frames",
        ),
        results,
    )
    csv_table(
        output / "held-contact-points.csv",
        (*key_columns, "cohort", "points", *POINT_FIELDS),
        held,
    )
    csv_table(
        output / "point-scores.csv",
        (
            *key_columns,
            "field",
            "reference",
            *rates,
            "new_correct",
            "new_wrong",
            "lost",
            "unaligned_trial",
            "unscorable_aligned_trial",
            "candidate_sets_scorable",
            "candidate_sets_containing_reference",
            "singletons",
            "singletons_correct",
            "singletons_wrong",
            "ai_draft_wrong",
            "human_corrected_wrong",
            "human_reviewed_wrong",
        ),
        points,
    )


def levels(output: Path, assessment: Row, test: list[Row]) -> None:
    rows = [
        [
            *(
                item[key]
                for key in (
                    "axis",
                    "strength",
                    "boundary",
                    "split",
                    "family",
                    "status",
                    "applicable",
                )
            )
        ]
        for item in assessment["levels"]
    ]
    groups = defaultdict(list)
    families = {item["family"] for item in assessment["levels"]}
    for row in test:
        for family in families:
            groups[row["axis"], row["strength"], row["boundary"], family].extend(
                check["status"]
                for check in row["checks"]
                if check["applicable"]
                and (family == "all" or check["family"] == family)
            )
    for (axis, strength, boundary, family), statuses in sorted(groups.items()):
        status = (
            "fail"
            if "fail" in statuses
            else "undetermined"
            if not statuses or "undetermined" in statuses
            else "pass"
        )
        rows.append([axis, strength, boundary, "test", family, status, len(statuses)])
    csv_table(
        output / "level-results.csv",
        (
            "axis",
            "strength",
            "boundary",
            "split",
            "family",
            "decision",
            "applicable_seed_checks",
        ),
        rows,
    )
    ranges = []
    for row in assessment["ranges"]:
        end = []
        for key in (
            "last_pass_measured",
            "first_nonpass_measured",
            "first_fail_measured",
        ):
            items = row[key]
            observed = (
                ""
                if items is None
                else "|".join(
                    f"{coord}="
                    + "/".join(
                        decimal(item[f]) for f in ("minimum", "median", "maximum")
                    )
                    for coord, item in items.items()
                )
            )
            end.append(observed)
        ranges.append(
            [
                *(
                    row[k]
                    for k in (
                        "axis",
                        "boundary",
                        "split",
                        "family",
                        "last_contiguous_pass",
                        "first_nonpass",
                        "first_nonpass_status",
                        "first_fail",
                    )
                ),
                "|".join(str(level) for level in row["other_passing_levels"]),
                *end,
            ]
        )
    csv_table(
        output / "precision-ranges.csv",
        (
            "axis",
            "boundary",
            "split",
            "family",
            "last_pass",
            "first_nonpass",
            "first_nonpass_status",
            "first_fail",
            "other_passes",
            "measured_at_last_pass",
            "measured_at_first_nonpass",
            "measured_at_first_fail",
        ),
        ranges,
    )


@dataclass(frozen=True)
class Sources:
    work: Path
    freeze_path: Path
    manifest: Path

    @property
    def development(self) -> Path:
        return self.work / "development-assessment"

    @property
    def test(self) -> Path:
        return self.work / "confirmation-assessment"


def replay_evidence(
    output: Path, sources: Sources, assessment: Row, proof: Row
) -> None:
    manifest = read(sources.manifest)
    ids = sorted(row["clip_id"] for row in manifest["clips"])
    ordinals = {name: index for index, name in enumerate(ids)}
    manifest_rows = {row["clip_id"]: row for row in manifest["clips"]}
    splits = {
        name: split
        for split in ("train", "val", "test")
        for name in manifest["splits"][split]["clip_ids"]
    }
    csv_table(
        output / "rng-clips.csv",
        ("clip_number", "clip", "split", "camera_order"),
        [
            [
                number,
                name,
                splits[name],
                "|".join(cam["camera_id"] for cam in manifest_rows[name]["cameras"]),
            ]
            for name, number in ordinals.items()
        ],
    )
    ledger = json.loads(
        "[" + ",".join((sources.work / "budget.jsonl").read_text().splitlines()) + "]"
    )
    complete = [row for row in ledger if row["event"] == "completed"]
    expected = {
        "development": assessment["replay_result_sha256"],
        "confirmation": proof["conditions"],
    }
    seen = {"development": {}, "confirmation": {}}
    records, alignment_rows = [], []
    edits: dict[str, list[list[Any]]] = defaultdict(list)
    for seq, condition in enumerate(complete, 1):
        stage, label = condition["condition"].split("/")
        path = sources.work / stage / f"{label}.json"
        pin = fingerprint(path)
        if (
            pin != condition["result_sha256"]
            or pin != expected[stage][label]
            or label in seen[stage]
        ):
            raise ValueError(f"Result hash disagreement for {stage}/{label}")
        seen[stage][label] = pin
        replay = read(path)
        diag = replay["diagnostic_by_clip"]
        edits_for_condition = {
            clip: row["edits"] for clip, row in diag.items() if "edits" in row
        }
        edit_counts = Counter(
            edit["action"] for group in edits_for_condition.values() for edit in group
        )
        records.append(
            [
                seq,
                stage,
                label,
                replay["condition"]["seed"],
                pin,
                replay["condition_sha256"],
                digest(replay["measurements_by_clip"]),
                digest(diag),
                digest(edits_for_condition),
                digest(replay["indexes"]),
                decimal(condition["condition_wall_seconds"]),
                decimal(condition["cumulative_wall_seconds"]),
                condition["database_bytes"],
                condition["database_bytes_left"],
                decimal(condition["condition_process_cpu_seconds"]),
                decimal(condition["condition_postgres_cpu_seconds"]),
                sum(row.get("requested_edits", 0) for row in diag.values()),
                *(
                    edit_counts[action]
                    for action in (
                        "deleted",
                        "added",
                        "shifted",
                        "outside_window",
                        "collision",
                    )
                ),
            ]
        )
        for clip, rows in edits_for_condition.items():
            evidence = {
                (item["frame"], item["kind"]): item["supported"]
                for item in diag[clip]["checked_destination_evidence"]
            }
            for edit in rows:
                original, before, after = (
                    edit[k] for k in ("original", "before", "after")
                )
                kind = (original or after)[1]
                action = edit["action"]
                group = (
                    stage
                    if replay["condition"]["axis"] == "E4"
                    else "deletion-and-addition"
                )
                edits[group].append(
                    [
                        seq,
                        ordinals[clip],
                        kind,
                        action,
                        original[0] if original is not None else None,
                        before[0] if before is not None else None,
                        after[0] if after is not None else None,
                        ""
                        if edit["previously_supported"] is None
                        else int(edit["previously_supported"]),
                        int(evidence[tuple(after)])
                        if action in ("added", "shifted")
                        else "",
                    ]
                )
    if seen != expected or len(complete) != 138:
        raise ValueError("Missing or extra replay conditions in the publication inputs")
    for stage in expected:
        for clip, rows in sorted(
            read(sources.work / f"{stage}-e-alignment.json").items()
        ):
            alignment_rows.extend(
                [
                    stage,
                    ordinals[clip],
                    row["original_frame"],
                    row["kind"],
                    row["selected_frame"],
                    row["hold_reason"],
                    row["evidence_sha256"],
                ]
                for row in rows
            )
    csv_table(
        output / "replay-ledger.csv",
        (
            "condition_number",
            "phase",
            "condition",
            "seed",
            "result_sha256",
            "condition_sha256",
            "trajectory_ledger_sha256",
            "diagnostic_ledger_sha256",
            "edit_ledger_sha256",
            "c5_index_sha256",
            "wall_seconds",
            "cumulative_wall_seconds",
            "db_bytes",
            "db_bytes_left",
            "process_cpu_seconds",
            "postgres_cpu_seconds",
            "requested_e_edits",
            "deleted",
            "added",
            "shifted",
            "outside_window",
            "collision",
        ),
        records,
    )
    csv_table(
        output / "e-alignment.csv",
        (
            "phase",
            "clip_number",
            "original_frame",
            "kind",
            "selected_frame",
            "hold_reason",
            "evidence_sha256",
        ),
        alignment_rows,
    )
    for group, rows in edits.items():
        csv_table(
            output / f"e-edits-{group}.csv",
            (
                "condition_number",
                "clip_number",
                "kind",
                "action",
                "original_frame",
                "base_frame",
                "destination_frame",
                "previously_supported",
                "destination_supported",
            ),
            rows,
        )


def whole_match(output: Path, sources: Sources, records: list[Row]) -> None:
    columns = set()
    rows = {}
    kinds = {"unavailable": "U", "bounds": "B", "reference": "R", "exact": "E"}
    for label in sorted({record["label"] for record in records}):
        with gzip.open(
            sources.test / f"{label}-evidence.json.gz", "rt", encoding="utf-8"
        ) as handle:
            evidence = json.load(handle)
        for boundary in BOUNDARIES:
            index = evidence[boundary]["whole_match_statistics"]["c5_cells"]
            row = {}
            for metric, cells in index.items():
                for cell in cells.values():
                    if (
                        cell["subject_type"] != "team"
                        or cell["filters"]
                        and metric != "point.terminal_cause_count"
                    ):
                        continue
                    item = cell["value"]
                    cause = cell["filters"].get("terminal_cause")
                    key = "/".join(
                        part
                        for part in (metric, cell["subject_id"], cause)
                        if part is not None
                    )
                    if key in row:
                        raise ValueError(
                            f"Duplicate whole-match cell for {label}/{boundary}/{key}"
                        )
                    columns.add(key)
                    row[key] = ":".join(
                        [
                            kinds[item["estimate_kind"]],
                            decimal(item["value"]),
                            decimal(item["lower_bound"]),
                            decimal(item["upper_bound"]),
                            str(item["numerator"]),
                            str(item["denominator"]),
                        ]
                    )
            rows[label, boundary] = row
    keys = sorted(columns)
    csv_table(
        output / "whole-match-results.csv",
        ("condition", "boundary", *keys),
        [
            [label, boundary, *(row.get(key, "") for key in keys)]
            for (label, boundary), row in rows.items()
        ],
    )


def publish(output: Path, sources: Sources) -> None:
    freeze = read(sources.freeze_path)
    freeze_pin = fingerprint(sources.freeze_path)
    assessment = read(sources.development / "assessment.json")
    assessment_resources = read(sources.development / "resources.json")
    proof = read(sources.work / "confirmation-replay.json")
    started = read(sources.test / "started.json")
    scored = read(sources.test / "receipt.json")
    if (
        freeze_pin != proof["freeze_sha256"]
        or freeze_pin != scored["freeze_sha256"]
        or started["freeze_sha256"] != freeze_pin
        or scored["test_score_runs"] != 1
        or scored["test_scores_sha256"]
        != fingerprint(sources.test / "test-scores.json")
        or scored["whole_match_statistics_sha256"]
        != fingerprint(sources.test / "whole-match-statistics.json")
        or freeze["fixed_inputs"]["manifest_sha256"] != fingerprint(sources.manifest)
        or started["replay_receipt_sha256"]
        != fingerprint(sources.work / "confirmation-replay.json")
        or assessment_resources["assessment_data_sha256"]
        != fingerprint(sources.development / "assessment.json")
        or proof["budget_sha256"] != fingerprint(sources.work / "budget.jsonl")
    ):
        raise ValueError("The freeze, replay, and scoring chain did not match")
    dev_rows = read(sources.development / "condition-assessment.json")
    test_rows = read(sources.test / "test-scores.json")
    if (
        len(dev_rows) != 540
        or len(test_rows) != 96
        or Counter(row["split"] for row in dev_rows)
        != dict.fromkeys(DEVELOPMENT_SPLITS, 180)
        or any(row["split"] != "test" for row in test_rows)
    ):
        raise ValueError("Stored grading scope differs from the registered populations")
    output.mkdir(exist_ok=True, parents=True)
    for boundary in BOUNDARIES:
        packed_checks(
            output,
            f"development-criteria-{boundary}.csv",
            [r for r in dev_rows if r["boundary"] == boundary],
        )
    packed_checks(output, "test-criteria.csv", test_rows)
    conditions(output, [*dev_rows, *test_rows])
    levels(output, assessment, test_rows)
    replay_evidence(output, sources, assessment, proof)
    whole_match(output, sources, test_rows)
    for axis in freeze["selection"]:
        name = f"sensitivity-{axis}.png"
        with Image.open(sources.development / name) as image:
            image.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE).save(
                output / name, optimize=True
            )
    write(
        output / "execution-evidence.json",
        {
            "c14_acceptance": read(sources.work / "c14-control/receipt.json"),
            "c17_overlap": read(sources.work / "c17-overlap.json"),
            "c17_overlap_receipt_sha256": fingerprint(
                sources.work / "c17-overlap.json"
            ),
            "b_reference": read(sources.work / "b-reference/receipt.json"),
            "b_reference_receipt_sha256": fingerprint(
                sources.work / "b-reference/receipt.json"
            ),
            "development_assessment": assessment_resources,
            "development_controls": assessment["controls"],
            "confirmation_replay": proof,
            "test_scoring_start": started,
            "test_scoring": scored,
            "test_scoring_receipt_sha256": fingerprint(sources.test / "receipt.json"),
            "publication_outputs_sha256": {
                path.name: fingerprint(path)
                for path in sorted(output.iterdir())
                if path.name != "execution-evidence.json"
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    publish(args.output, Sources(args.work, args.freeze, args.manifest))


if __name__ == "__main__":
    main()
