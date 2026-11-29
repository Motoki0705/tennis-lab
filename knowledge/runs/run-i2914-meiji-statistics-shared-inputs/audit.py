"""Run the PostgreSQL statistics audit of the pinned Meiji multiview-v5 release."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import insert

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.models import Organization, Team
from src.tennis_scene.analytics.identity.attribution import SHOT_ATTRIBUTION_FIELDS
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS

V5_PIN = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
PROJECTS_PIN = "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0"
SUBJECT_TYPES = ("team", "pair", "player")
COUNTS = (
    "numerator",
    "denominator",
    "candidate_count",
    "resolved_count",
    "unknown_count",
)


def digest(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def save(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def confirmation_cell_sums(cells: list[dict[str, Any]], key: str) -> dict[str, Any]:
    by_basis: dict[str, Any] = {}
    for cell in cells:
        evidence = cell["filters"]["confirmation_evidence"]
        for basis, counts in evidence.get(key, {}).items():
            total = by_basis.setdefault(
                basis,
                {
                    "candidates": 0,
                    "adopted": 0,
                    "excluded_by_reason": Counter(),
                    "unknown_by_reason": Counter(),
                },
            )
            for field in ("candidates", "adopted"):
                total[field] += counts[field]
            for field in ("excluded_by_reason", "unknown_by_reason"):
                total[field].update(counts[field])
    return by_basis


def metrics_coverage(cells: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for cell in cells:
        grouped[cell["metric_id"]][cell["subject_type"]].append(cell)
    if set(grouped) != set(METRIC_DEFINITIONS):
        raise ValueError("The generated cells do not cover every metric definition")
    report = {}
    for metric, subjects in grouped.items():
        report[metric] = {}
        for kind, rows in subjects.items():
            unknown: Counter[str] = Counter()
            excluded: Counter[str] = Counter()
            for row in rows:
                unknown.update(row["unknown_by_reason"])
                excluded.update(row["excluded_by_reason"])
            counts = {
                "definition_version": rows[0]["definition_version"],
                **{key: sum(row[key] for row in rows) for key in COUNTS},
                "cells_by_status": dict(Counter(row["status"] for row in rows)),
                "unknown_by_reason": dict(unknown),
                "excluded_by_reason": dict(excluded),
                "confirmation_route_cell_sums": confirmation_cell_sums(
                    rows, "by_route"
                ),
            }
            numbering = confirmation_cell_sums(rows, "by_numbering_basis")
            if numbering:
                counts["numbering_cell_sums_by_basis"] = numbering
            if metric.startswith(("serve.", "return.")):
                counts["cells"] = [
                    {
                        **{
                            key: row[key]
                            for key in ("subject_id", "id", "status", *COUNTS)
                        },
                        "confirmation_evidence": {
                            key: value
                            for key, value in row["filters"][
                                "confirmation_evidence"
                            ].items()
                            if key != "excluded_units"
                        },
                    }
                    for row in rows
                ]
            report[metric][kind] = counts
    return report


def verify_attributions(
    attributions: list[dict[str, Any]], shots: list[dict[str, Any]]
) -> None:
    if not attributions or any(
        set(row) != set(SHOT_ATTRIBUTION_FIELDS) for row in attributions
    ):
        raise ValueError("Unexpected S3 row contract")
    by_shot = {row["ball_event_id"]: row for row in attributions}
    if len(by_shot) != len(attributions):
        raise ValueError("S3 returned duplicate attribution rows")
    expected = {key for key, row in by_shot.items() if row["in_point"]}
    observed = set()
    for shot in shots:
        for view in shot["views"]:
            key = view["ball_event_id"]
            if key not in expected:
                continue
            s3 = by_shot[key]
            attribution = view["attribution"]
            for stats_field, s3_field in (
                ("team", "scoring_team"),
                ("pair", "pair_key"),
                ("player", "global_player_id"),
                ("team_missing_reason", "scoring_team_missing_reason"),
                ("pair_missing_reason", "pair_missing_reason"),
                ("player_missing_reason", "identity_missing_reason"),
            ):
                if attribution[stats_field] != s3[s3_field]:
                    raise ValueError(
                        f"S6 differs from S3 for {stats_field} on shot {key}"
                    )
            observed.add(key)
    if observed != expected:
        raise ValueError("S6 did not reference every S3 in-point shot")


def contact_height_holds(
    report: dict[str, Any], exported: dict[str, Any]
) -> dict[str, int]:
    in_point = {
        row["ball_event_id"] for row in exported["shot_attributions"] if row["in_point"]
    }
    features = {row["id"]: row for row in exported["shot_geometry_features"]}
    reasons: Counter[str] = Counter()
    for shot in report["shot_results"]:
        by_event = {
            features[key]["ball_event_id"]: features[key]
            for key in shot["shot_geometry_ids"]
        }
        for view in shot["views"]:
            event_id = view["ball_event_id"]
            if event_id not in in_point:
                continue
            feature = by_event.get(event_id)
            if feature is None:
                reasons[shot["excluded_reason"] or "geometry_missing"] += 1
            elif feature["bins_json"].get("contact_height") is None:
                quality = feature["quality_json"]
                if quality["contact_height_bin_ambiguous"]:
                    reason = "boundary_spanned"
                elif not quality["contact_window_fully_observed"]:
                    reason = "incomplete_contact_window"
                else:
                    reason = "height_outside_bin_range"
                reasons[reason] += 1
    height = report["availability"]["bins.contact_height"]
    if reasons.total() != height["total"] - height["available"]:
        raise ValueError("Height-bin holds do not account for the unassigned shots")
    return dict(reasons)


def verify_evidence(
    evidence: dict[str, Any],
    cell: dict[str, Any],
    release: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if evidence["metric_snapshot"]["id"] != cell["id"]:
        raise ValueError("Evidence came from a different snapshot")
    actual_ids: dict[str, list[int]] = defaultdict(list)
    expected_by_clip = {row["clip_id"]: row for row in manifest["clips"]}
    samples = []
    for item in evidence["evidence"]:
        actual_ids[item["group"]].append(item["id"])
        if item["group"] != "denominator_support_ball_event_ids":
            continue
        row = item["record"]
        source = row["source"]
        if source["clip_frame"] != row["event"]["frame"]:
            raise ValueError("Evidence source does not reference the annotated shot")
        clip_id = row["clip"]["clip_id"]
        verified = row["clip"]["provenance"]
        expected = expected_by_clip[clip_id]
        if (
            verified["scene_npz"] != expected["exports"]["scene/scene"]
            or not (release / verified["scene_npz"]["path"]).is_file()
        ):
            raise ValueError(f"Wrong v5 scene for {clip_id}")
        if not row["event"]["provenance_json"]:
            raise ValueError(f"Missing annotation provenance for {clip_id}")
        geometry_pin = {
            "scene_schema_version": 5,
            "manifest_sha256": V5_PIN,
            "scene_npz_sha256": verified["scene_npz"]["sha256"],
            "event_detection_sha256": expected["ball_events"]["component"]["sha256"],
        }
        for rows in (row["geometry"], row["flight_arcs"]):
            if not rows or not any(
                all(
                    record["quality_json"].get(key) == value
                    for key, value in geometry_pin.items()
                )
                for record in rows
            ):
                raise ValueError(f"Missing pinned geometry evidence for {clip_id}")
        kind = cell["subject_type"]
        if kind == "player" and (
            not row["identity_maps"] or not row["hitter_estimates"]
        ):
            raise ValueError("Missing S2 or S3 player evidence")
        if kind == "pair" and not row["pair_assignments"]:
            raise ValueError("Missing S3 pair evidence")
        clip = json.loads((release / expected["clip_json"]["path"]).read_bytes())
        expected_frames = {
            camera["camera_id"]: round(
                (
                    clip["global_start_sec"]
                    + source["clip_frame"] / clip["fps"]
                    + camera["offset_sec"]
                )
                * camera["source_fps"]
            )
            for camera in clip["cameras"]
        }
        frames = {
            camera["camera_id"]: camera["source_frame"] for camera in source["cameras"]
        }
        if frames != expected_frames or len(frames) != 4:
            raise ValueError(f"Evidence source frame mismatch for {clip_id}")
        samples.append(
            {
                "clip_id": clip_id,
                "source_event_id": row["event"]["source_event_id"],
                "clip_frame": source["clip_frame"],
                "source_frames": frames,
                "scene_npz": verified["scene_npz"],
            }
        )
    if not samples or actual_ids != {
        key: ids for key, ids in cell["source_ids"].items() if ids
    }:
        raise ValueError("Missing snapshot evidence or wrong source IDs")
    return {
        "cell": cell,
        "source_frame_lookups": sum(len(sample["source_frames"]) for sample in samples),
        "sample": samples[0],
    }


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--recheck-height-holds",
        action="store_true",
        help="recheck the height-bin reasons from the saved PostgreSQL export",
    )
    args = parser.parse_args()

    if args.recheck_height_holds:
        first = (args.output / "gen-first.json").read_bytes()
        summary = json.loads((args.output / "coverage.json").read_bytes())
        if (
            digest(first) != summary["replay_sha256"]
            or first != (args.output / "gen-second.json").read_bytes()
        ):
            raise ValueError(
                "Existing generation reports differ from the recorded replay"
            )
        exported = json.loads((args.output / "export.json").read_bytes())
        summary["contact_height_bin_holds"] = contact_height_holds(
            json.loads(first), exported
        )
        previous = summary.pop("bin_missing_by_reason", None)
        if previous is not None:
            summary["overlapping_bin_holds"] = previous
        save(args.output / "coverage.json", summary)
        print(json.dumps(summary["contact_height_bin_holds"], sort_keys=True))
        return

    source_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "src"], check=True)
    data_root = args.data_root.resolve()
    root = data_root / "tennis_multiview/processed/meiji_4cam"
    release = root / "benchmarks/multiview-v5"
    manifest_bytes = (release / "manifest.json").read_bytes()
    if digest(manifest_bytes) != V5_PIN:
        raise ValueError("Unexpected multiview-v5 manifest SHA-256")
    manifest = json.loads(manifest_bytes)
    args.output.mkdir(parents=True)
    timings = {}

    def call(label: str, *command: str) -> bytes:
        start = time.monotonic()
        print(f"{label} started", flush=True)
        path = args.output / f"{label}.json"
        with path.open("wb") as stream:
            subprocess.run(
                [sys.executable, "-m", "src.tennis_scene.analytics", *command],
                check=True,
                stdout=stream,
            )
        timings[label] = round(time.monotonic() - start, 3)
        print(f"{label} done in {timings[label]}s", flush=True)
        return path.read_bytes()

    call("db-upgrade", "db", "upgrade")
    call("db-check", "db", "check")
    engine = analytics_engine()
    try:
        with engine.begin() as connection:
            postgres = connection.exec_driver_sql("SHOW server_version").scalar_one()
            org = connection.scalar(
                insert(Organization)
                .values(slug="v5-audit", name="V5 Audit")
                .returning(Organization.id)
            )
            owner = str(
                connection.scalar(
                    insert(Team)
                    .values(organization_id=org, slug="v5-audit", name="V5 Audit")
                    .returning(Team.id)
                )
            )
    finally:
        engine.dispose()

    ids = json.loads(
        call(
            "ingest",
            "ingest",
            "--data-root",
            str(data_root),
            "--release-root",
            str(release),
            "--manifest-sha256",
            V5_PIN,
            "--projects",
            str(root / "projects.json"),
            "--projects-sha256",
            PROJECTS_PIN,
            "--owner-team",
            owner,
        )
    )
    ingest = ("--owner-team", owner, "--ingest-run", str(ids["ingest_run_id"]))
    match = ("--owner-team", owner, "--match-context", str(ids["match_context_id"]))
    pinned = ("--benchmark", str(release), "--manifest-sha256", V5_PIN, *ingest)
    call("hitter", "hitter", *pinned)
    geometry = json.loads(call("geometry", "geometry", *pinned))
    if geometry["scene_schema_version"] != 5:
        raise ValueError("Geometry did not use SceneResult v5")
    call("identity", "identity", *pinned)
    attributions = json.loads(call("attributions", "attributions", *ingest))

    flags = (
        "metrics",
        "generate",
        "--manifest-sha256",
        V5_PIN,
        "--identity-manifest-sha256",
        V5_PIN,
        *match,
    )
    first, second = call("gen-first", *flags), call("gen-second", *flags)
    if first != second:
        raise ValueError("Statistics generation changed between runs")
    report = json.loads(first)
    if report["clip_count"] != 69 or report["clips_by_split"] != {
        "train": 47,
        "val": 11,
        "test": 11,
    }:
        raise ValueError("Unexpected clip coverage")
    cells = report["metric_snapshots"]
    exported = json.loads(call("export", "export", *match))
    if exported["shot_attributions"] != attributions:
        raise ValueError("Export and attributions CLI disagree")
    if {cell["id"] for cell in cells} != {
        row["id"] for row in exported["metric_snapshots"]
    }:
        raise ValueError("The replay did not return the persisted snapshot IDs")
    exported_filters = {
        row["id"]: row["filters"] for row in exported["metric_snapshots"]
    }
    if any(exported_filters[cell["id"]] != cell["filters"] for cell in cells):
        raise ValueError("Export did not preserve the snapshot's population evidence")
    verify_attributions(attributions, report["shot_results"])

    examples = {}
    subjects = {}
    for kind in SUBJECT_TYPES:
        rows = [cell for cell in cells if cell["subject_type"] == kind]
        cell = max(
            (
                row
                for row in rows
                if row["metric_id"] == "conditional.point_win_rate"
                and "contact_height" in row["filters"]["bins"]
                and row["numerator"] > 0
            ),
            key=lambda row: (row["denominator"], -row["id"]),
        )
        evidence = json.loads(
            call(
                f"evidence-{kind}",
                "metrics",
                "evidence",
                "--owner-team",
                owner,
                "--id",
                str(cell["id"]),
            )
        )
        examples[kind] = verify_evidence(evidence, cell, release, manifest)
        subjects[kind] = {
            "subjects": sorted({row["subject_id"] for row in rows}),
            "cells_by_status": dict(Counter(row["status"] for row in rows)),
        }

    cell = next(
        row
        for row in cells
        if (row["metric_id"], row["subject_type"], row["subject_id"])
        == ("conditional.landing_out_rate", "team", "B")
        and row["filters"]["bins"] == {"landing_lane": "right"}
        and "landing_result" not in row["filters"]
    )
    exclusion = json.loads(
        call(
            "evidence-excluded-landing",
            "metrics",
            "evidence",
            "--owner-team",
            owner,
            "--id",
            str(cell["id"]),
        )
    )
    rejected = [
        item
        for item in exclusion["evidence"]
        if item["group"] == "excluded_ball_event_ids"
    ]
    if (
        cell["denominator"]
        or not rejected
        or [item["id"] for item in rejected]
        != cell["source_ids"]["excluded_ball_event_ids"]
    ):
        raise ValueError("Dependent line confirmations were not exposed as exclusions")
    details = cell["filters"]["confirmation_evidence"]["excluded_units"]
    for item in rejected:
        record = item["record"]
        if record["confirmation"] != details[str(item["id"])] or not all(
            camera["source_frame"] is not None for camera in record["source"]["cameras"]
        ):
            raise ValueError("Excluded landing could not be traced")
    excluded_landing = {
        "snapshot_id": cell["id"],
        "units": len(rejected),
        "example": details[str(rejected[0]["id"])],
    }

    attempts = exported["serve_attempts"]
    points = report["point_results"]
    summary = {
        "source_head": source_head,
        "postgres": postgres,
        "manifest_sha256": V5_PIN,
        "projects_sha256": PROJECTS_PIN,
        "generation": report["generation"],
        "replay_sha256": digest(first),
        "clip_count": report["clip_count"],
        "clips_by_split": report["clips_by_split"],
        "snapshot_count": len(cells),
        "cells_by_status": dict(Counter(row["status"] for row in cells)),
        "coverage": subjects,
        "availability": report["availability"],
        "geometry_availability": geometry["overall"]["availability"],
        "contact_height_bin_holds": contact_height_holds(report, exported),
        "overlapping_bin_holds": {
            axis: dict(
                Counter(
                    reason
                    for row in report["shot_results"]
                    if row["excluded_reason"] is None
                    if (reason := row["bin_withheld_reasons"].get(axis)) is not None
                )
            )
            for axis in (
                "contact_height",
                "landing_lane",
                "landing_depth",
                "landing_course",
            )
        },
        "net_crossing_status_counts": report["net_crossing_status_counts"],
        "net_crossings_outside_span": report["net_crossings_outside_span"],
        "landing_missing_by_reason": report["landing_missing_by_reason"],
        "point_terminal_causes": dict(
            Counter(row["terminal_cause"] or "(none)" for row in points)
        ),
        "point_terminal_holds": dict(
            Counter(row["terminal_binding_reason"] or "(none)" for row in points)
        ),
        "point_diagnostics": dict(
            Counter(
                diagnostic["reason"]
                for row in points
                for diagnostic in row["diagnostics"]
            )
        ),
        "serve_context_holds": dict(
            Counter(
                reason
                for row in report["shot_results"]
                for view in row["views"]
                if (reason := view.get("serve_context_hold")) is not None
            )
        ),
        "shot_excluded_by_reason": dict(
            Counter(
                row["excluded_reason"]
                for row in report["shot_results"]
                if row["excluded_reason"]
            )
        ),
        "attempt_results": dict(Counter(row["result"] for row in attempts)),
        "attempt_numbers": dict(Counter(str(row["serve_number"]) for row in attempts)),
        "attempt_holds": {
            key: dict(
                Counter(row["evidence_json"].get(key) or "(none)" for row in attempts)
            )
            for key in ("result_reason", "number_reason", "replay_reason")
        },
        "attribution_count": len(attributions),
        "in_point_attribution_count": sum(row["in_point"] for row in attributions),
        "attribution_holds": {
            key: dict(Counter(row[key] or "(none)" for row in attributions))
            for key in (
                "identity_missing_reason",
                "pair_missing_reason",
                "scoring_team_missing_reason",
            )
        },
        "examples": examples,
        "excluded_landing_example": excluded_landing,
        "timing_seconds": timings,
    }
    save(args.output / "metrics-coverage.json", metrics_coverage(cells))
    save(args.output / "coverage.json", summary)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "clip_count",
                    "snapshot_count",
                    "source_head",
                    "replay_sha256",
                    "attempt_numbers",
                    "timing_seconds",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    run()
