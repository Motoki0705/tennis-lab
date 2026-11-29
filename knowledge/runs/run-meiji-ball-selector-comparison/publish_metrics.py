"""Verify completed run receipts and export compact tables for the knowledge node."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fixed_inputs import BUNDLE, pinned_json, verify_file
from measure import SCOPES, WIDTHS
from predict import CONDITIONS

from src.tennis_scene.evaluation.ball3d.storage import read_json
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic


def table(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    data = list(rows)
    columns = list(dict.fromkeys(key for row in data for key in row))
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {
                key: f"{value:.8g}" if type(value) is float else value
                for key, value in row.items()
            }
            for row in data
        )


def flat(prefix: str, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        f"{prefix}_{key}": value
        for key, value in row.items()
        if not isinstance(value, (dict, tuple, list))
    }


def readout_rows(
    doc: Mapping[str, Any], widths: tuple[int, ...]
) -> Iterable[dict[str, Any]]:
    for method in CONDITIONS:
        for source, thresholds in doc["methods"][method]["metrics"].items():
            for width in widths:
                strata = thresholds[str(width)]
                source_width = next(
                    iter(strata["source_threshold_px_by_size"].values())
                )
                if len(strata["source_threshold_px_by_size"]) != 1:
                    raise ValueError(
                        "Published table expects the fixed, common source size"
                    )
                for status, scopes in strata.items():
                    if status == "source_threshold_px_by_size":
                        continue
                    for scope in SCOPES if width == 10 else ("all_frames",):
                        score = scopes[scope]
                        for readout, row in score["readouts_2d"].items():
                            yield {
                                "method": method,
                                "reference": source,
                                "status": status,
                                "scope": scope,
                                "readout": readout,
                                "strict_match_source_px": source_width,
                                **{
                                    key: value
                                    for key, value in row.items()
                                    if not isinstance(value, dict)
                                },
                                **flat("distance_source_px", row["distance_px"]),
                                **{
                                    key: value
                                    for threshold, counts in row["gross_error"].items()
                                    for key, value in flat(
                                        f"gross_fhd_{threshold}", counts
                                    ).items()
                                },
                            }


def geometry_rows(doc: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for method in CONDITIONS:
        report = doc["methods"][method]
        for source, thresholds in report["metrics"].items():
            for status, scopes in thresholds["10"].items():
                if status == "source_threshold_px_by_size":
                    continue
                base = {"method": method, "reference": source, "status": status}
                for scope, score in scopes.items():
                    row = score["loco"]
                    yield {
                        **base,
                        "scope": scope,
                        "held_out": "pooled",
                        **flat("loco", row),
                        **flat("source_px", row["error_px"]),
                        **flat("all_view_3d", score["all_view_3d"]),
                    }
                for camera, row in report["loco_by_camera"][source][status].items():
                    pct = row["median_p90_p95_source_px"]
                    error = (
                        {}
                        if pct is None
                        else dict(
                            zip(
                                ("source_px_median", "source_px_p90", "source_px_p95"),
                                pct,
                                strict=True,
                            )
                        )
                    )
                    yield {
                        **base,
                        "scope": "all_frames",
                        "held_out": camera,
                        **flat("loco", row),
                        **error,
                    }


def oracle_rows(doc: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for source, thresholds in doc["methods"]["R"]["metrics"].items():
        for width in WIDTHS:
            for status, scopes in thresholds[str(width)].items():
                if status == "source_threshold_px_by_size":
                    continue
                oracle = scopes["all_frames"]["candidate_oracle"]
                for method in CONDITIONS[1:]:
                    other = doc["methods"][method]["metrics"][source][str(width)][
                        status
                    ]["all_frames"]["candidate_oracle"]
                    if oracle != other:
                        raise ValueError("Candidate upper bound changed by condition")
                for metric, values in oracle.items():
                    yield {
                        "reference": source,
                        "status": status,
                        "match_width": width,
                        "metric": metric,
                        **values,
                    }


def event_rows(doc: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for method in CONDITIONS:
        for scope, row in doc["methods"][method]["rule_events"].items():
            for fold, events in row["folds"].items():
                for kind, score in events.items():
                    yield {
                        "method": method,
                        "timing_reference_scope": scope,
                        "fold": fold,
                        "kind": kind,
                        "covered_source_frames": row["covered_source_frames"],
                        **score,
                    }


def pair_rows(doc: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for contrast, refs in doc["pairs"].items():
        for source, data in refs.items():
            for stratum, scopes in data["projection_pairs"].items():
                for scope, row in scopes.items():
                    pairs = {}
                    for subset in ("common", "recovered", "lost"):
                        points = row[subset]
                        pairs[f"{subset}_count"] = points["count"]
                        pairs.update(flat(f"{subset}_left_px", points["baseline_px"]))
                        pairs.update(flat(f"{subset}_right_px", points["candidate_px"]))
                    yield {
                        "comparison": contrast,
                        "reference": source,
                        "status": stratum,
                        "scope": scope,
                        "eligible": row["eligible"],
                        "failure_to_success": row["failure_to_success"],
                        "success_to_failure": row["success_to_failure"],
                        **pairs,
                    }


def bootstrap_rows(doc: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    for contrast, refs in doc["pairs"].items():
        for source, data in refs.items():
            for width, boot in data["bootstrap_observed"].items():
                for metric, row in boot["candidate_minus_baseline"].items():
                    interval = row["interval_95"] or (None, None)
                    yield {
                        "comparison": contrast,
                        "reference": source,
                        "match_width": width,
                        "metric": metric,
                        "clips": boot["clips"],
                        "resamples": boot["resamples"],
                        "seed": boot["seed"],
                        "estimate": row["delta"],
                        "lower_95": interval[0],
                        "upper_95": interval[1],
                        "valid_resamples": row["valid_resamples"],
                    }


def compact_search(history: Mapping[str, Any]) -> dict[str, Any]:
    result = {}
    for tag, row in history.items():
        result[tag] = {
            key: row[key] for key in ("config", "decision_metrics", "prediction_sha256")
        }
        result[tag]["observed_by_reference_and_scope"] = {
            ref: {
                scope: {
                    "2d": flat("selected", score["readouts_2d"]["selected"]),
                    "loco": flat("loco", score["loco"]),
                }
                for scope, score in row[f"{ref}_observed"].items()
            }
            for ref in ("external", "audit")
        }
        result[tag]["cost"] = {
            key: value for key, value in row["cost"].items() if key != "by_clip"
        }
    return result


def publish(output: Path, destination: Path) -> None:
    selected = read_json(BUNDLE / "selection.json")
    if selected != read_json(output / "val/selection-candidate.json"):
        raise ValueError("Stored val selection differs from the committed selection")
    test = read_json(output / "test/completed.json")
    start = read_json(output / "test/started.json")
    if (
        any(test[key] != value for key, value in start.items())
        or test["conditions"] != selected["conditions"]
    ):
        raise ValueError("Test execution differs from the frozen conditions")
    verify_file(BUNDLE / "selection.json", test["selection_sha256"])
    for path, sha in (
        ("prepared/val/manifest.json", selected["val_preparation_sha256"]),
        ("prepared/test/manifest.json", test["test_preparation_sha256"]),
        ("val/search.json", selected["val_search_sha256"]),
    ):
        verify_file(output / path, sha)
    docs = {
        split: pinned_json(output / split / "metrics.json", sha)
        for split, sha in (
            ("val", selected["val_metrics_sha256"]),
            ("test", test["test_metrics_sha256"]),
        )
    }
    video = read_json(output / "review/review-manifest.json")
    for row in video["examples"].values():
        verify_file(output / "review" / row["filename"], row["sha256"])
    destination.mkdir(parents=True, exist_ok=False)
    for split, doc in docs.items():
        for method in CONDITIONS:
            tag = selected["prediction_tags"][method] if split == "val" else method
            verify_file(
                output / split / "predictions" / tag / "predictions.json",
                doc["methods"][method]["prediction_sha256"],
            )
            if doc["methods"][method]["config"] != selected["conditions"][method]:
                raise ValueError(f"Method config changed: {split}/{method}")
        for name, rows in (
            ("2d", readout_rows(doc, (10,))),
            ("2d-sensitivity", readout_rows(doc, (4, 20))),
            ("loco", geometry_rows(doc)),
            ("oracle", oracle_rows(doc)),
            ("rule-events", event_rows(doc)),
            ("projection-pairs", pair_rows(doc)),
            ("bootstrap", bootstrap_rows(doc)),
        ):
            table(destination / f"{split}-{name}.csv", rows)
        write_json_atomic(
            destination / f"{split}-cost-and-traces.json",
            {
                method: {key: row[key] for key in ("cost", "selection")}
                for method, row in doc["methods"].items()
            },
        )
        write_json_atomic(destination / f"{split}-2d-pairs.json", doc["paired_2d"])
    write_json_atomic(
        destination / "val-search-summary.json",
        compact_search(read_json(output / "val/search.json")),
    )
    write_json_atomic(
        destination / "val-conditional-additions.json",
        docs["val"]["conditional_additions"],
    )
    write_json_atomic(destination / "test-receipt.json", test)
    write_json_atomic(destination / "review-manifest.json", video)
    for file in sorted(destination.iterdir()):
        print(f"{dual_sha256(file)}  {file.stat().st_size:7d}  {file.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Completed experiment directory"
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        required=True,
        help="New directory for verified tables",
    )
    args = parser.parse_args()
    publish(args.output, args.record_dir)


if __name__ == "__main__":
    main()
