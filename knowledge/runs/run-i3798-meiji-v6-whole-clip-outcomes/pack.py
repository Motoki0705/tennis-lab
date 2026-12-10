"""Write compact point and strict-cell tables for the knowledge bundle."""

import csv
import json
import os
import sys
from hashlib import file_digest
from pathlib import Path

ROOT = Path(sys.argv[1])
MODES = ("reviewed_sequence", "annotated_sequence", "auto")
BAD_MATCHES = {"wrong", "same_source_disagrees", "reference_same_source_disagrees"}
NO_INDEPENDENT_REFERENCE = {
    "same_source_agrees", "reference_same_source_agrees", "reference_unresolved", "reference_missing"
}


def camera_evidence():
    review = Path(__file__).with_name("terminal-camera-review.json")
    data = json.loads(review.read_text())
    if data["schema_version"] != 1:
        raise ValueError("Expected raw camera review version 1")
    release = Path(os.environ.get("DATA_ROOT", "data")) / (
        "tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
    )
    result = {}
    for row in data["observations"]:
        key = (row["split"], row["clip"])
        if (
            key in result
            or row["split"] not in ("train", "val")
            or row["basis"] != "raw_camera_pixels"
        ):
            raise ValueError(f"Unexpected raw camera reference: {key}")
        with (release / row["video_path"]).open("rb") as video:
            if file_digest(video, "sha256").hexdigest() != row["video_sha256"]:
                raise ValueError(f"Raw camera content differs for {key}")
        result[key] = row
    return result


def camera_confirmation(camera, split, clip, value):
    observation = camera.get((split, clip))
    if observation is None or observation["terminal_cause"] != value:
        raise ValueError(f"{split}/{clip}: independent terminal confirmation unavailable")
    return observation["terminal_cause"]


def read(mode, product):
    return json.loads((ROOT / f"{mode}-{product}.json").read_text())


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write(name, rows):
    path = ROOT / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)


def point_rows(mode, camera):
    yield (
        "split",
        "clip",
        "before_winner",
        "before_hold",
        "after_winner",
        "after_cause",
        "after_hold",
        "winner_reference",
        "winner_comparison",
        "cause_reference",
        "cause_comparison",
        "raw_camera_cause",
        "serve_comparison",
        "prior_determinations_changed",
        "decision",
    )
    for row in read(mode, "local-points"):
        old, new, ref = row["baseline"], row["variant"], row["verification"]
        assert row["split"] in ("train", "val")
        yield (
            row["split"],
            row["clip_id"],
            old["winner_side"],
            old["hold_reason"],
            new["winner_side"],
            new["terminal_cause"],
            new["hold_reason"],
            ref["winner_side"]["reference"],
            ref["winner_side"]["status"],
            ref["terminal_cause"]["reference"],
            ref["terminal_cause"]["status"],
            camera.get((row["split"], row["clip_id"]), {}).get("terminal_cause"),
            encoded(
                [
                    {
                        "event": serve["source_event_id"],
                        "number": serve["serve_number"],
                        "result": serve["serve_result"],
                    }
                    for serve in ref["serve_attempts"]
                ]
            ),
            encoded(row.get("previous_determinations_changed", {})),
            encoded(new.get("decision")),
        )


def series_rows(mode, camera):
    yield (
        "split",
        "clip",
        "kind",
        "event",
        "before",
        "after",
        "prediction",
        "hold_reason",
        "status",
        "reference",
        "reference_sources",
        "reference_reason",
        "new_confirmation",
        "raw_camera_cause",
    )
    for row in read(mode, "series-reference")["records"]:
        assert row["split"] in ("train", "val")
        yield (
            row["split"],
            row["clip"],
            row["kind"],
            row["source_event"],
            encoded(row["before"]),
            encoded(row["value"]),
            encoded(row["prediction"]),
            row["hold"],
            row["status"],
            encoded(row["reference_values"]),
            encoded(row["reference_sources"]),
            row["reference_reason"],
            int(row["new_confirmation"]),
            camera.get((row["split"], row["clip"]), {}).get("terminal_cause")
            if row["kind"] == "terminal_cause" else None,
        )


def cell_rows(mode):
    yield (
        "metric",
        "subject_type",
        "subject_id",
        "version",
        "conditions",
        "old_value",
        "new_value",
        "old_bounds",
        "new_bounds",
        "old_numerator",
        "new_numerator",
        "old_denominator",
        "new_denominator",
        "old_coverage",
        "new_coverage",
    )
    for row in read(mode, "strict-cells"):
        key = row["cell"]
        before, after = row["before"] or {}, row["after"] or {}
        yield (
            key["metric_id"],
            key["subject_type"],
            key["subject_id"],
            key["bin_version"],
            encoded(key["conditions"]),
            before.get("value"),
            after.get("value"),
            encoded([before.get("lower_bound"), before.get("upper_bound")]),
            encoded([after.get("lower_bound"), after.get("upper_bound")]),
            before.get("numerator"),
            after.get("numerator"),
            before.get("denominator"),
            after.get("denominator"),
            encoded(
                [
                    before.get(field)
                    for field in (
                        "estimate_kind",
                        "candidate_count",
                        "resolved_count",
                        "unknown_count",
                        "status",
                    )
                ]
            ),
            encoded(
                [
                    after.get(field)
                    for field in (
                        "estimate_kind",
                        "candidate_count",
                        "resolved_count",
                        "unknown_count",
                        "status",
                    )
                ]
            ),
        )


def rollup(groups):
    return {
        split: {
            column: sum(row.get(column, 0) for row in kinds.values())
            for column in ("confirmed", "held", "strict", "practical", "teacher")
        }
        for split, kinds in groups.items()
    }


def acceptance(camera):
    archived = json.loads(Path(__file__).with_name("baseline-consumers.json").read_text())
    if archived["schema_version"] != 1 or set(archived["modes"]) != set(MODES):
        raise ValueError("Expected the archived baseline consumers for the three V6 modes")
    result = {}
    for mode in MODES:
        previous = archived["modes"][mode]
        point_mode = "reviewed_sequence" if mode == "annotated_sequence" else mode
        local = read(point_mode, "local-summary")
        series = read(mode, "series-reference")
        downstream = read(mode, "downstream")
        required = ("train", "val")
        split_counts = [local["counts_by_split"][split] for split in required]
        expected_before = [24, 6] if mode == "auto" else [26, 3]
        if [row["baseline_winners"] for row in split_counts] != expected_before or any(
            row["previous_winner_changed"] for row in split_counts
        ):
            raise ValueError(f"{mode}: winner baseline or retention contract failed")
        if mode != "auto" and sum(row["current_winners"] for row in split_counts) < 44:
            raise ValueError(f"{mode}: fewer than 44 local winners")
        local_checks = local["verification_of_new_or_changed_values"]
        for split in required:
            for field, statuses in local_checks[split].items():
                if any(
                    count for status, count in statuses.items() if status in BAD_MATCHES
                ):
                    raise ValueError(
                        f"{mode}/{split}/{field}: local determination mismatch: {statuses}"
                    )
        supplemental = {"local": {}, "series": {}}
        for row in read(point_mode, "local-points"):
            old, new = row["baseline"]["terminal_cause"], row["variant"]["terminal_cause"]
            if (
                new not in ("unknown", "other")
                and new != old
                and row["verification"]["terminal_cause"]["status"] in NO_INDEPENDENT_REFERENCE
            ):
                supplemental["local"][row["clip_id"]] = camera_confirmation(
                    camera, row["split"], row["clip_id"], new
                )
        for row in series["records"]:
            if not row["new_confirmation"] or row["status"] not in NO_INDEPENDENT_REFERENCE:
                continue
            if row["kind"] == "terminal_cause":
                supplemental["series"][row["clip"]] = camera_confirmation(
                    camera, row["split"], row["clip"], row["value"]
                )
            elif row["kind"] == "serve_result":
                raise ValueError(f"{mode}/{row['clip']}: serve result needs independent confirmation")
        for split in required:
            if local_checks[split]["serve_result"].keys() & NO_INDEPENDENT_REFERENCE:
                raise ValueError(f"{mode}/{split}: local serve result needs independent confirmation")
        wrong = [
            (row["clip"], row["kind"], row["status"])
            for row in series["records"]
            if row["new_confirmation"] and row["status"] in BAD_MATCHES
        ]
        if wrong:
            raise ValueError(f"{mode}: series determination mismatch: {wrong}")
        if set(downstream["qa_before"]) != set(required) or set(
            downstream["qa_after"]
        ) != set(required):
            raise ValueError(f"{mode}: QA must only contain train and val")
        if previous["strict_cells_before"] != downstream["strict_cells_before"]:
            raise ValueError(f"{mode}: strict baseline cell population differs")
        result[mode] = {
            "local_counts": local["counts_by_split"],
            "local_new_references": local_checks,
            "raw_camera_terminal_checks": supplemental,
            "local_held_winner_predictions": local["held_winner_predictions"],
            "series_new_references": {
                split: [
                    row
                    for row in entries
                    if row["group"] == "new_or_changed_confirmation"
                ]
                for split, entries in series["counts"].items()
            },
            "series_held_winner_predictions": {
                "before": previous["series_held"],
                "after": series["held_winner_predictions"]["after"],
            },
            "series_held_baseline_with_revised_selection": series["held_winner_predictions"]["before"],
            "facts_before": previous["facts_before"],
            "facts_baseline_with_revised_selection": rollup(downstream["facts_before"]),
            "qa_before": previous["qa_before"],
            "facts_after": rollup(downstream["facts_after"]),
            **{
                key: downstream[key]
                for key in (
                    "qa_after",
                    "strict_cells_before",
                    "strict_cells_after",
                    "strict_cells_changed",
                    "strict_values_changed",
                    "policy_sha256",
                )
            },
        }
    for row in read("reviewed_sequence", "local-points"):
        if (
            row["clip_id"].split("/")[-1] in ("clip_006", "clip_041")
            and row["variant"]["winner_side"] is not None
        ):
            raise ValueError(f"Expected an unresolved winner for {row['clip_id']}")
    return result


if __name__ == "__main__":
    camera = camera_evidence()
    evidence = acceptance(camera)
    for mode in MODES:
        if mode != "annotated_sequence":
            write(f"{mode}-points.csv", point_rows(mode, camera))
        write(f"{mode}-series.csv", series_rows(mode, camera))
        write(f"{mode}-strict-cells.csv", cell_rows(mode))
    (ROOT / "acceptance.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
