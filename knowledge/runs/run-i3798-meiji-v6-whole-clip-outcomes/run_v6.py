"""Replay whole-point rules and the existing readers on pinned, read-only V6 scopes."""

from __future__ import annotations

import argparse
import os
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from assessment import SPLITS, clip_deltas
from downstream import (
    SUPPLEMENTAL_TABLES,
    auto_tables,
    cell_deltas,
    fact_results,
    projection_record,
    qa_records,
    reviewed_tables,
    series,
    statistic_cells,
    validate_outcome_scope,
)
from inputs import (
    CONTAINERS,
    GT_POLICY,
    ReviewedReplay,
    read_inputs,
    series_delta,
    write,
)
from sqlalchemy import URL
from verify_series import compare_series

from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.point_outcome import rules
from src.tennis_scene.analytics.point_outcome.auto_point import (
    PointSegment,
    stored_outcome,
)
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    ball_out_of_player_reach,
)
from src.tennis_scene.analytics.point_outcome.inputs import (
    digest_json,
    read_unlabeled_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence import baseline, joint
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    project_sequence,
)
from src.tennis_scene.analytics.profiles import resolve_profile
from src.utils.inference_benchmark_inputs import read_pinned_json

HERE = Path(__file__).resolve().parent
FIXED = Path("knowledge/runs/run-i3737-meiji-v6-fact-hold-policy")
DATA = Path(os.environ.get("DATA_ROOT", "data"))
ROOT = DATA / "tennis_multiview/processed/meiji_4cam"


def validate_db_config():
    """Set a private local process URL without printing container credentials."""
    for mode, (container, port, database) in CONTAINERS.items():
        suffix = "REVIEWED" if mode == "reviewed_sequence" else "AUTO"
        target = "ISSUE3777_" + suffix + "_DSN"
        if target in os.environ:
            continue
        identity = subprocess.check_output(
            [
                "docker",
                "inspect",
                "--format",
                '{{index .Config.Labels "org.tennis-lab.tennis-web.v6-owner"}}',
                container,
            ],
            text=True,
        ).strip()
        if identity != "parent-3714":
            raise ValueError("Dedicated DB owner does not match")
        user, password = (
            subprocess.check_output(
                ["docker", "exec", container, "printenv", key], text=True
            ).rstrip("\n")
            for key in ("POSTGRES_USER", "POSTGRES_PASSWORD")
        )
        os.environ[target] = URL.create(
            "postgresql+psycopg", user, password, "127.0.0.1", port, database
        ).render_as_string(hide_password=False)


def local_record(outcome, events, old):
    return {
        "outcome": outcome,
        "events": {event.source_event_id: event.frame for event in events},
        "changed": old is not None and outcome != old,
        "trace": {
            "restarts": [
                {
                    "previous_serve_id": row.previous_serve_id,
                    "restart_id": row.restart_id,
                    "condition": row.condition,
                    "contact_window": row.contact_window,
                    "relaxed": row.condition.startswith(
                        ("same_side_after_", "same_player_after_", "residual_ball")
                    ),
                }
                for row in outcome.decision.restarts
            ]
            if outcome.decision is not None
            else []
        },
        "scene": None,
    }


def old_predict(track, events, **options):
    return rules._predict_ordered(
        track,
        events,
        **{
            key: value
            for key, value in options.items()
            if key
            in {
                "mode",
                "profile",
                "match_format",
                "retry_candidates",
                "dead_ball_ids",
                "bounded_contacts",
                "excluded_contact_windows",
            }
        },
    )


def reviewed(tables, policy, players_path):
    replay = ReviewedReplay(
        SimpleNamespace(
            replay_only=False, players=players_path, meiji_root=ROOT, data_root=DATA
        ),
        tables,
        policy,
    )
    old, new = {}, {}
    for name, observed in replay.timed.items():
        clip = replay.clips[name]
        clip_id = clip["id"]
        segment = PointSegment(0, len(observed.track.valid), "clip_start")
        with patch.object(baseline, "predict_point", old_predict):
            before = baseline.infer_local_point(
                observed,
                replay.match,
                segment,
                replay.roster,
                bounded_contacts=True,
            ).outcome
        players = {
            event_id: attempt.fields["server_player"].value
            for (clip_name, event_id), attempt in replay.players.attempts.items()
            if clip_name == name
            and "possible_track_relink" not in attempt.holds
            and "server_player" in attempt.fields
        }
        after = baseline.infer_local_point(
            observed,
            replay.match,
            segment,
            replay.roster,
            bounded_contacts=True,
            serving_players=players,
        ).outcome
        old[clip_id] = local_record(before, observed.events, None)
        new[clip_id] = local_record(after, observed.events, before)
    return old, new, replay


def project_reviewed(replay):
    with patch.object(
        joint, "resolve_clip_timing", lambda clip: replay.timed[clip.clip_id]
    ):
        return project_sequence(
            replay.match,
            replay.players,
            terminal_mode=replay.terminal,
            sequence_rules=replay.rules,
        )


def auto(tables):
    root = ROOT / "benchmarks/multiview-v6"
    rows = {
        row["clip_id"]: row
        for row in read_pinned_json(root / "manifest.json", V6_MANIFEST)["clips"]
    }
    clips = {row["id"]: row for row in tables["clips"]}
    streams = {row["clip_id"]: row for row in tables["event_streams"]}
    [ingest] = tables["ingest_runs"]
    [match] = tables["match_contexts"]
    profile = resolve_profile(
        dataset_id=match["dataset_id"], sport_type=match["sport_type"]
    )
    assert ingest["summary_json"]["oracle_clip_boundaries"]
    assert ingest["summary_json"]["event_source"] == "rule"
    fmt = ingest["summary_json"]["match_format"]
    old, new = {}, {}
    for record in tables["point_outcome_predictions"]:
        clip_id = record["clip_id"]
        name = clips[clip_id]["clip_id"]
        observed = read_unlabeled_observations(root, rows[name])
        coverage = record["provenance_json"]["coverage"]
        stream = streams[clip_id]
        assert (
            stream["input_sha256"] == observed.observation_sha256
            and coverage == stream["coverage"]
        )
        mask = np.zeros(observed.frames, dtype=bool)
        for start, end in coverage:
            mask[start:end] = True
        track = observed.trajectory(mask)
        evidence = record["evidence_json"]
        events = tuple(
            rules.GeometryEvent(**event) for event in evidence["input_events"]
        )
        retry = tuple(evidence["retry_candidates"])
        saved = stored_outcome(record)
        assert (
            old_predict(
                track,
                events,
                mode="auto_events",
                profile=profile,
                match_format=fmt,
                retry_candidates=retry,
            )
            == saved
        ), f"{name}: saved Auto prediction mismatch"
        reach = ball_out_of_player_reach(
            track,
            observed.arrays["player_position"],
            observed.arrays["player_valid"],
            4,
        )
        outcome = rules.predict_point(
            track,
            events,
            mode="auto_events",
            profile=profile,
            match_format=fmt,
            retry_candidates=retry,
            one_point_per_clip=True,
            ball_out_of_reach=reach,
        )
        old[clip_id] = local_record(saved, events, None)
        new[clip_id] = local_record(outcome, events, saved)
    return old, new


def point_results(mode, clips, old, new, reference, out):
    summary, changed = clip_deltas(clips, old, new, reference, mode)
    by_id = {clip["id"]: clip for clip in clips}
    details = {row["clip_id"]: row for row in changed}
    holds = {}
    for split in SPLITS:
        ids = [key for key, clip in by_id.items() if clip["split"] == split]
        summary["counts_by_split"][split].update(
            baseline_winners=sum(
                old[k]["outcome"].winner_side is not None for k in ids
            ),
            current_winners=sum(new[k]["outcome"].winner_side is not None for k in ids),
            previous_winner_changed=sum(
                old[k]["outcome"].winner_side
                not in (None, new[k]["outcome"].winner_side)
                for k in ids
            ),
        )
        if split == "test":
            continue
        predictions = {}
        for key in ids:
            clip = by_id[key]
            result = new[key]["outcome"]
            if clip["clip_id"] not in details:
                details[clip["clip_id"]] = {
                    "clip_id": clip["clip_id"],
                    "split": split,
                    "baseline": old[key]["outcome"].to_record(),
                    "variant": result.to_record(),
                    "verification": reference.grade(
                        clip, result, new[key]["events"], mode
                    ),
                }
            if result.hold_reason is not None:
                group = predictions.setdefault(result.hold_reason, Counter())
                group["held"] += 1
                usable = (
                    [
                        row
                        for row in result.decision.hypotheses
                        if row.winner_side is not None
                    ]
                    if result.decision
                    else []
                )
                if usable:
                    top = max(usable, key=lambda row: row.weight)
                    expected = details[clip["clip_id"]]["verification"]["winner_side"][
                        "reference"
                    ]
                    group["predicted"] += 1
                    if expected is not None:
                        group["compared"] += 1
                        group["correct"] += top.winner_side == expected
        holds[split] = predictions
    summary["held_winner_predictions"] = holds
    write(
        out / f"{mode}-local-points.json", [details[name] for name in sorted(details)]
    )
    write(out / f"{mode}-local-summary.json", summary)
    print(
        mode,
        {split: row for split, row in summary["counts_by_split"].items()},
        flush=True,
    )


def downstream(mode, orig, new, policy, fact_names, scope, out, truth, benchmark):
    series_before, series_after = series(orig, mode), series(new, mode)
    fact_policy = FactPolicy.load(
        (
            FIXED / f"{'auto' if mode == 'auto' else 'reviewed_sequence'}-policy.json"
        ).read_bytes()
    )
    old_ledger, before = fact_results(orig, fact_names, scope, fact_policy)
    new_ledger, after = fact_results(new, fact_names, scope, fact_policy)
    write(
        out / f"{mode}-series-reference.json",
        compare_series(orig, new, old_ledger, new_ledger, truth, GT_POLICY, benchmark),
    )
    qa_before = qa_records(orig, mode, old_ledger, fact_policy)[1]
    qa_after = qa_records(new, mode, new_ledger, fact_policy)[1]
    strict_before, strict_after = (
        statistic_cells(orig, policy),
        statistic_cells(new, policy),
    )
    cells = cell_deltas(strict_before, strict_after)
    # Strict match-level cells are compared on the original full match.
    write(out / f"{mode}-strict-cells.json", cells)
    write(
        out / f"{mode}-series.json",
        series_delta(orig["clips"], series_before[1], series_after[1]),
    )
    write(
        out / f"{mode}-downstream.json",
        {
            "facts_before": before,
            "facts_after": after,
            "qa_before": qa_before,
            "qa_after": qa_after,
            "strict_cells_before": len(strict_before),
            "strict_cells_after": len(strict_after),
            "strict_values_changed": sum(
                row["value_or_interval_changed"] for row in cells
            ),
            "strict_cells_changed": len(cells),
            "series_before": series_before[0],
            "series_after": series_after[0],
            "policy_sha256": fact_policy.sha256,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=CONTAINERS)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--annotated-only", action="store_true")
    parser.add_argument("--players", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "v6")
    args = parser.parse_args()
    if args.annotated_only and args.mode != "reviewed_sequence":
        parser.error("--annotated-only requires the reviewed sequence scope")
    validate_db_config()
    mode = args.mode
    out = args.output
    out.mkdir(exist_ok=True)
    tables, policy, names, scope, truth, reference = read_inputs(mode)
    validate_outcome_scope(tables, mode)
    if mode == "reviewed_sequence":
        if args.players is None:
            parser.error("reviewed_sequence requires --players")
        old, new, replay = reviewed(tables, policy, args.players)
    else:
        old, new = auto(tables)
    point_results(mode, tables["clips"], old, new, reference, out)
    if args.local_only:
        return
    if mode == "reviewed_sequence":
        project = project_reviewed(replay)
        print("projection:", digest_json(projection_record(project)), flush=True)
        current = reviewed_tables(
            tables, project, replay.ledger, replay.gt, replay.benchmark, policy
        )
    else:
        current = auto_tables(tables, new, policy)
    benchmark = (
        replay.benchmark
        if mode == "reviewed_sequence"
        else IdentityBenchmark.load(ROOT / "benchmarks/multiview-v6", V6_MANIFEST)
    )
    if not args.annotated_only:
        downstream(mode, tables, current, policy, names, scope, out, truth, benchmark)
    if mode == "reviewed_sequence":
        annotated = InputPolicy.for_mode(
            "annotated_sequence",
            oracle=False,
            sequence_identity=tables["ingest_runs"][0]["summary_json"][
                "identity_condition"
            ],
        )
        annotated_before = {
            key: value
            for key, value in tables.items()
            if key not in SUPPLEMENTAL_TABLES
        }
        annotated_after = {
            key: value
            for key, value in current.items()
            if key not in SUPPLEMENTAL_TABLES
        }
        downstream(
            "annotated_sequence",
            annotated_before,
            annotated_after,
            annotated,
            names - SUPPLEMENTAL_TABLES,
            scope,
            out,
            truth,
            benchmark,
        )


if __name__ == "__main__":
    main()
