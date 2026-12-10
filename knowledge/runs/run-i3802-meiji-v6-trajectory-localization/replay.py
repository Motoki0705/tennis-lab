"""Re-run S4 against read-only Meiji V6 scope snapshots."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sqlalchemy import text

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.geometry import _reconcile_events, _shot_record
from src.tennis_scene.analytics.facts.reader import read_fact_tables
from src.tennis_scene.analytics.facts.references import align_events, for_scored_splits
from src.tennis_scene.analytics.geometry import GeometryEvent, extract_geometry
from src.tennis_scene.analytics.geometry_v4 import read_native_geometry
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.input_policy import validate_input_scope
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.inputs import read_unlabeled_observations
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.utils.inference_benchmark_inputs import read_pinned_json

LINE_CALLS = ("in", "out_wide", "out_long", "out_both")
BIN_AXES = ("landing_depth", "landing_lane", "landing_course", "contact_height")
SPLITS = ("train", "val", "test")


def replay(connection, tables, release, benchmark, auto):
    """Reuse the writer's geometry and encoding with the existing event stream."""
    base = {r["ball_event_id"]: r for r in tables["shot_geometry_features"]}
    profiles = {
        r["id"]: CourtNetProfile.from_record(r)
        for r in tables["court_net_profiles"]
    }
    [profile_id] = {row["profile_id"] for row in base.values()}
    profile = profiles[profile_id]
    by_clip = defaultdict(list)
    for event in tables["ball_events"]:
        by_clip[event["clip_id"]].append(event)
    release_rows = {
        row["clip_id"]: row
        for row in read_pinned_json(release / "manifest.json", V6_MANIFEST)["clips"]
    }
    assert tables["ingest_runs"][0]["v4_manifest_sha256"] == V6_MANIFEST
    results = {}
    for row in tables["clips"]:
        clip_id = row["clip_id"]
        if auto:
            observation = read_unlabeled_observations(release, release_rows[clip_id])
            metadata = row["metadata_json"]
            assert metadata["scene_assembly"]["sha256"] == observation.assembly_sha256
            assert (row["fps"], row["num_frames"]) == (observation.fps, observation.frames)
            covered = np.ones(observation.frames, dtype=bool)
            for interval in metadata["unlabelable_intervals"]:
                covered[interval["start"] : interval["end"] + 1] = False
            track = observation.trajectory(covered)
            event_rows = sorted(by_clip[row["id"]], key=lambda r: (r["frame"], r["id"]))
            ids = {r["source_event_id"]: r["id"] for r in event_rows}
            # The writer sets S4 eligibility and court side before point attribution.
            events = tuple(
                GeometryEvent(
                    r["source_event_id"], r["frame"], r["kind"], r["subtype"], r["frame_uncertainty"],
                    base[r["id"]]["quality_json"]["hitter_court_side"]
                    if r["id"] in base else (r["court_side"] or 0),
                    r["status"],
                    in_point=r["statistical_eligible"],
                    excluded_reason=r["excluded_reason"],
                )
                for r in event_rows
            )
            match_format = "doubles"
        else:
            clip = read_native_geometry(benchmark.clips[clip_id])
            assert (clip.scene_npz_sha256, clip.split) == (row["scene_npz_sha256"], row["split"])
            events, ids, _ = _reconcile_events(
                connection, owner_team_id=1, clip_db_id=row["id"], clip=clip,
            )
            track, match_format = clip.trajectory, clip.match_format
        result = extract_geometry(track, events, profile=profile, match_format=match_format)
        for shot in result.shots:
            event_id = ids[shot.shot_event.source_event_id]
            before = base[event_id]
            results[event_id] = {
                **before, **_shot_record(shot, track.fps),
                "quality_json": {
                    key: before["quality_json"][key]
                    for key in ("scene_schema_version", "manifest_sha256", "scene_npz_sha256",
                                "event_detection_sha256", "scene_assembly_sha256", "ball_observation_sha256")
                    if key in before["quality_json"]
                } | shot.quality,
            }
    assert set(base) == set(results)
    return base, results


def categorical(row):
    q = row["quality_json"]
    zone = q["contact_zone"]
    result = {"contact_zone": (zone["zone"], zone["missing_reason"])}
    call = row["landing_result"]
    result["landing_result"] = (
        call if call in LINE_CALLS else None,
        row["landing_missing_reason"] or q.get("landing_context_reason")
        or q.get("line_call_held_reason") or call,
    )
    for axis in BIN_AXES:
        evidence = q.get("landing_bin_evidence", {}).get(axis, {})
        reason = evidence.get("held_reason") or row["landing_missing_reason"]
        if axis == "contact_height":
            reason = (
                q["contact"].get("fit_missing_reason")
                or ("height_boundary_spanned" if q["contact_height_bin_ambiguous"] else None)
                or "height_bin_unavailable"
            )
        result[axis] = (row["bins_json"].get(axis), reason or "bin_unavailable")
    return result


def quantiles(values):
    values = list(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        **dict(zip(("min", "p10", "p50", "p90", "p95", "max"),
                   map(float, np.quantile(values, (0, .10, .50, .90, .95, 1))), strict=True)),
    }


def compare(tables, base, current):
    clips = {r["id"]: r for r in tables["clips"]}
    counts = {split: defaultdict(Counter) for split in SPLITS}
    changes = []
    diagnostics = defaultdict(list)
    depth = defaultdict(Counter)
    for event_id, new in current.items():
        old = base[event_id]
        clip = clips[new["clip_id"]]
        split = clip["split"]
        before, after = categorical(old), categorical(new)
        for side, row, values in (("before", old, before), ("after", new, after)):
            if old["landing_source_kind"] is not None:
                record = depth[split]
                record["baseline_landing_cohort"] += side == "before"
                record[f"{side}_held"] += values["landing_depth"][0] is None
            for key, (value, reason) in values.items():
                counts[split][key][f"{side}:confirmed" if value is not None else f"{side}:{reason}"] += 1
            for field in ("contact_height_m", "incoming_speed_mps", "outgoing_speed_mps",
                          "first_bounce_x_m", "first_bounce_y_m"):
                counts[split][field][f"{side}:confirmed" if row[field] is not None else f"{side}:missing"] += 1

        for key, (old_value, _) in before.items():
            new_value = after[key][0]
            if old_value is not None and new_value is not None and new_value != old_value:
                counts[split][key]["changed_confirmed"] += 1
                if split != "test":
                    changes.append({
                        "split": split, "clip": clip["clip_id"], "shot_frame": old["contact_frame"],
                        "kind": key, "before": old_value, "after": new_value,
                        "contact_before_m": old["quality_json"]["contact"]["position_xyz_m"],
                        "contact_after_m": new["quality_json"]["contact"]["position_xyz_m"],
                        "landing_before_m": old["quality_json"].get("landing_analysis_xyz_m"),
                        "landing_after_m": new["quality_json"].get("landing_analysis_xyz_m"),
                        "contact_fit_frame": new["quality_json"]["contact"]["fractional_frame"],
                        "bounce_fit_frame": new["quality_json"].get("first_bounce_evidence", {}).get("fractional_frame"),
                        "reason": {
                            "contact_zone": "fitted contact crosses a zone edge",
                            "contact_height": "fitted contact crosses a height edge",
                            "landing_depth": "fitted ground contact crosses a depth edge",
                            "landing_lane": "fitted ground contact crosses a lane edge",
                            "landing_result": "fitted ground contact or service box changes the line call",
                            "landing_course": "fitted contact or ground contact changes the court half in X",
                        }[key],
                    })
        for field in ("contact_height_m", "incoming_speed_mps", "outgoing_speed_mps",
                      "first_bounce_x_m", "first_bounce_y_m"):
            if old[field] is not None and new[field] is not None and old[field] != new[field]:
                counts[split][field]["changed_confirmed"] += 1
        if split == "test":
            continue
        for key, edge in (("contact_zone", new["quality_json"]["contact_zone"]),
                          ("landing_depth", new["quality_json"].get("landing_bin_evidence", {}).get("landing_depth", {}))):
            if after[key][0] is None and edge.get("boundary_distance_m") is not None:
                diagnostics[f"{split}:{key}:held_distance_m"].append(edge["boundary_distance_m"])
        for kind, block in (("contact", new["quality_json"]["contact"]),
                            ("bounce", new["quality_json"].get("first_bounce_evidence", {}))):
            fit = block.get("fit")
            if fit is None or block.get("fit_missing_reason") is not None:
                continue
            prefix = f"{split}:{kind}"
            for key in ("flight_disagreement_m", "ground_disagreement_m", "ground_height_error_m"):
                if fit[key] is not None:
                    diagnostics[f"{prefix}:{key}"].append(abs(fit[key]))
            for side in ("before", "after"):
                diagnostics[f"{prefix}:rms_m"].append(fit[side]["residual_rms_m"])
                diagnostics[f"{prefix}:extrapolation_s"].append(fit[side]["extrapolation_s"])
    return {
        "counts": counts, "depth_on_baseline_landing_cohort": depth,
        "fit_diagnostics": {key: quantiles(values) for key, values in sorted(diagnostics.items())},
    }, changes


def references(tables, base):
    """The parent's fixed landing cohort, with one reference per physical shot."""
    gt_releases = {
        r["id"] for r in tables["point_outcome_gt_releases"] if r["gt_sha256"] == TERMINAL_GT_V2_SHA256
    }
    assert len(gt_releases) == 1
    clips = {r["id"]: r for r in tables["clips"] if r["split"] != "test"}
    gt = {
        r["clip_id"]: r for r in tables["point_outcome_gt_labels"]
        if r["clip_id"] in clips and r["release_id"] in gt_releases
    }
    attempts = {
        r["ball_event_id"]: r for r in tables["point_outcome_gt_serve_attempts"]
        if r["clip_id"] in clips and r["label_id"] in {label["id"] for label in gt.values()}
    }
    groups = defaultdict(list)
    for row in tables["ball_events"]:
        if row["clip_id"] in clips and row["in_point"] and row["status"] in ("certain", "probable", "uncertain"):
            groups[row["clip_id"]].append(row)
    truth = {}
    for cid, events in groups.items():
        live = sorted(events, key=lambda row: (row["frame"], row["id"]))
        shots = [row for row in live if row["kind"] == "shot"]
        serves = [row for row in shots if (row["subtype"] or "").startswith("serve")]
        last_serve = serves[-1]["frame"] if serves else -1
        for shot in shots:
            eid = shot["id"]
            geom = base.get(eid)
            if geom is None or not geom["quality_json"].get("line_call_bounds_m") or geom["first_bounce_frame"] is None:
                continue
            attempt = attempts.get(eid)
            if shot in serves:
                if attempt is not None and attempt["result"] in ("in", "fault"):
                    truth[eid] = ("in" if attempt["result"] == "in" else "out",
                                  f"serve_gt:{attempt['result_basis']}")
                continue
            if shot["frame"] < last_serve:
                continue
            if shot is shots[-1]:
                cause = gt[cid]["terminal_cause"]
                if cause in LINE_CALLS[1:]:
                    truth[eid] = ("out", "terminal_gt")
                elif cause == "unreturned":
                    truth[eid] = ("in", "terminal_gt")
                continue
            following = next((e for e in live if e["frame"] > geom["first_bounce_frame"]), None)
            if following is not None and following["kind"] == "shot" and following["court_side"] == -shot["court_side"]:
                truth[eid] = ("in", "returned")
    assert len(truth) == 173, len(truth)
    return truth


def compare_references(tables, truth, before, after):
    clips = {r["id"]: r for r in tables["clips"]}
    counts = defaultdict(Counter)
    outcomes = []
    for event_id, (label, source) in truth.items():
        a, b = before[event_id], after[event_id]
        clip = clips[a["clip_id"]]
        split = clip["split"]
        assert split in ("train", "val")
        counts[split]["references"] += 1
        outcomes.append({
            "split": split, "clip": clip["clip_id"], "frame": a["contact_frame"],
            "label": label, "source": source,
            **{f"{phase}_{key}": row[key] for phase, row in (("before", a), ("after", b))
               for key in ("landing_result", "line_margin_m", "landing_missing_reason")},
            "after_hold": b["quality_json"].get("landing_context_reason") or b["quality_json"].get("line_call_held_reason"),
        })
        for phase, row in (("before", a), ("after", b)):
            call = row["landing_result"]
            result = (
                ("correct" if (call == "in") == (label == "in") else "wrong")
                if call in LINE_CALLS else "held"
            )
            counts[split][f"{phase}_{result}"] += 1
            counts[split][f"{phase}_{result}:{source}"] += 1
    for split in ("train", "val"):
        for phase in ("before", "after"):
            counts[split][f"{phase}_abs_margin_m"] = quantiles(
                abs(r[f"{phase}_line_margin_m"]) for r in outcomes
                if r["split"] == split and r[f"{phase}_line_margin_m"] is not None
            )
    return counts, outcomes


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    benchmark = IdentityBenchmark.load(args.release, V6_MANIFEST)
    result = {"head": subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
              "manifest_sha256": V6_MANIFEST, "modes": {}}
    for mode, env in (("reviewed_sequence", "REVIEWED_DB_URL"), ("auto", "AUTO_DB_URL")):
        engine = analytics_engine(os.environ[env])
        with engine.begin() as connection:
            connection.execute(text("SET TRANSACTION READ ONLY"))
            tables, _ = read_fact_tables(connection, match_context_id=1, owner_team_id=1)
            for view in (("reviewed_sequence", "annotated_sequence") if mode == "reviewed_sequence" else ("auto",)):
                validate_input_scope(tables["ingest_runs"][0], view)
            before, after = replay(connection, tables, args.release, benchmark, mode == "auto")
        report, changes = compare(tables, before, after)
        result["modes"][mode] = report
        write_csv(args.output / f"{mode}-changes.csv", changes)
        if mode == "reviewed_sequence":
            truth = references(tables, before)
            report["line_references"], rows = compare_references(tables, truth, before, after)
            write_csv(args.output / "line-references.csv", rows)
            # The annotated_sequence read of this ingest uses the same V4 events
            # and S4 rows. The score binding affects the point readout.
            result["modes"]["annotated_sequence"] = report
            ref_tables = for_scored_splits(tables, {"train", "val"})
            annotated_before = before
        else:
            scored = for_scored_splits(tables, {"train", "val"})
            alignment = align_events(scored, ref_tables)
            bounce_ids = {
                (r["clip_id"], r["frame"]): r["id"] for r in scored["ball_events"] if r["kind"] == "bounce"
            }
            auto_truth = {}
            for aid, event in alignment.items():
                rid = event["id"]
                if aid not in before or rid not in truth or before[aid]["first_bounce_frame"] is None:
                    continue
                shot = before[aid]
                bounce_id = bounce_ids.get((shot["clip_id"], shot["first_bounce_frame"]))
                matched = alignment.get(bounce_id)
                if matched is not None and matched["kind"] == "bounce" and matched["frame"] == annotated_before[rid]["first_bounce_frame"]:
                    auto_truth[aid] = truth[rid]
            report["matched_line_references"], rows = compare_references(tables, auto_truth, before, after)
            write_csv(args.output / "auto-line-references.csv", rows)
        print(mode, "clips", len(tables["clips"]), "shots", len(after), flush=True)
    (args.output / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
