"""Read the pinned audit scopes and write deterministic JSON reports."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path

from sqlalchemy import Engine

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import (
    Record,
    json_export_bytes,
    json_export_sha256,
)
from src.tennis_scene.analytics.facts.audit import DEFAULT_SCORED_SPLITS, summarize
from src.tennis_scene.analytics.facts.configuration import ingest_configuration
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import Scope
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.policy_comparison import compare_readings
from src.tennis_scene.analytics.facts.qa_exclusions import qa_exclusion_reasons
from src.tennis_scene.analytics.facts.reader import project_facts, read_fact_tables
from src.tennis_scene.analytics.facts.readings import admissions
from src.tennis_scene.analytics.facts.references import (
    REFERENCE_BY_KIND,
    References,
    comparison_identity_value,
    for_scored_splits,
)
from src.tennis_scene.analytics.facts.scenes import export_scenes
from src.tennis_scene.analytics.facts.test_scoring import (
    TestScoringReceipt,
    ledger_for_test_policy,
)
from src.tennis_scene.analytics.hitter_v4 import FileRef
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.identity.pairs import (
    identity_spans,
    pair_key,
    stable_court_spans,
)
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.visual_labels import read_visual_labels


def _read(
    args: argparse.Namespace, engine: Engine
) -> tuple[dict[str, list[Record]], Scope, dict[str, list[Record]], Scope]:
    reference_id = args.reference_match_context
    reference_url = os.environ.get("FACTS_REFERENCE_DATABASE_URL")
    if reference_url and reference_id is None:
        raise ValueError(
            "FACTS_REFERENCE_DATABASE_URL requires --reference-match-context"
        )

    with engine.connect() as connection:
        connection.execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True
        )
        tables, scope = read_fact_tables(
            connection,
            ingest_run_id=args.ingest_run,
            match_context_id=args.match_context,
            owner_team_id=args.owner_team,
        )
        if reference_id is None:
            return tables, scope, tables, scope
        if not reference_url:
            truth, reference_scope = read_fact_tables(
                connection,
                match_context_id=reference_id,
                owner_team_id=scope.owner_team_id,
            )
            return tables, scope, truth, reference_scope
    reference_engine = analytics_engine(reference_url)
    try:
        with reference_engine.connect() as connection:
            connection.execution_options(
                isolation_level="REPEATABLE READ", postgresql_readonly=True
            )
            truth, reference_scope = read_fact_tables(
                connection,
                match_context_id=reference_id,
                owner_team_id=scope.owner_team_id,
            )
            return tables, scope, truth, reference_scope
    finally:
        reference_engine.dispose()


def _validate_timeline(tables: Tables, benchmark: IdentityBenchmark) -> Record:
    runs: Sequence[Record] = tables["ingest_runs"]
    [run] = runs
    if run["v4_manifest_sha256"] != benchmark.manifest_sha256:
        raise ValueError("Audit scope differs from the requested benchmark SHA-256")
    if {row["clip_id"] for row in tables["clips"]} != benchmark.clips.keys():
        raise ValueError("Audit scope differs from the benchmark clip inventory")
    for row in tables["clips"]:
        clip = benchmark.clips[row["clip_id"]]
        if row["metadata_json"].get("input_mode") != "auto":
            clip.validate_ingest(row)
        elif (
            (row["split"], row["num_frames"], row["fps"])
            != (clip.split, clip.frames, clip.fps)
            or abs(row["global_start_sec"] - clip.source_start_s) > 1e-9
            or abs(row["global_end_sec"] - clip.source_end_s) > 1e-9
        ):
            raise ValueError(
                f"{clip.clip_id}: Auto clip timeline differs from the benchmark"
            )
    return run


def _select_gt(tables: Tables, sha: str) -> dict[str, list[Record]]:
    releases = [
        row
        for row in tables["point_outcome_gt_releases"]
        if row["gt_sha256"] == sha and row["gt_version"] == 2
    ]
    if len(releases) != 1:
        raise ValueError(
            "Reference scope requires one stored outcome GT v2 release with this SHA-256"
        )
    labels = [
        row
        for row in tables["point_outcome_gt_labels"]
        if row["release_id"] == releases[0]["id"]
    ]
    ids = {row["id"] for row in labels}
    return {
        "point_outcome_gt_releases": releases,
        "point_outcome_gt_labels": labels,
        "point_outcome_gt_serve_attempts": [
            row
            for row in tables["point_outcome_gt_serve_attempts"]
            if row["label_id"] in ids
        ],
    }


def _native_identity_reference(
    benchmark: IdentityBenchmark, clips: list[Record]
) -> dict[str, list[Record]]:
    """Read annotation IDs for an annotated sequence scope without a separate GT ingest."""
    identities, pairs = [], []
    evidence = {"source": "annotation", "links_sha256": benchmark.sidecars.links_sha256}
    for row in clips:
        scene, _ = benchmark.clips[row["clip_id"]].read_scene(benchmark.sidecars)
        spans = identity_spans(scene)
        for span in spans:
            identities.append(
                {
                    "clip_id": row["id"],
                    "local_player_id": span.track_id,
                    "global_player_id": span.global_id,
                    "start_frame": span.start,
                    "end_frame": span.end,
                    "evidence_json": evidence,
                }
            )
        for span in stable_court_spans(scene, spans):
            if span.reason is not None:
                continue
            for side, slots in ((-1, span.negative_slots), (1, span.positive_slots)):
                members = tuple(
                    sorted(
                        gid for i in slots if (gid := spans[i].global_id) is not None
                    )
                )
                if members:
                    pairs.append(
                        {
                            "clip_id": row["id"],
                            "court_side": side,
                            "pair_key": pair_key(members),
                            "scoring_team": None,
                            "start_frame": span.start,
                            "end_frame": span.end,
                            "evidence_json": evidence,
                        }
                    )
    return {"player_identity_maps": identities, "team_pair_assignments": pairs}


def run(args: argparse.Namespace, engine: Engine) -> None:
    hold_policy = FactPolicy.load(args.policy.read_bytes()) if args.policy is not None else None
    if hold_policy is None and (args.score_test is not None or args.comparison_output is not None):
        raise ValueError("--score-test and --comparison-output require --policy")
    tables, scope, truth, truth_scope = _read(args, engine)
    # Storage tiers can place the benchmark behind a symlink inside DATA_ROOT.
    # Retain that path for video playback and verify files at their resolved paths.
    benchmark_root = Path(os.path.abspath(args.benchmark))
    data_root = Path(os.path.abspath(args.data_root))
    if not benchmark_root.is_relative_to(data_root):
        raise ValueError("The benchmark must be located under DATA_ROOT")
    benchmark = IdentityBenchmark.load(benchmark_root, args.manifest_sha256)
    ingest = _validate_timeline(tables, benchmark)
    reference_ingest = _validate_timeline(truth, benchmark)
    if ingest["summary_json"].get("input_mode") == "auto" and (
        not ingest["summary_json"].get("oracle_clip_boundaries")
        or args.reference_match_context is None
        or reference_ingest["summary_json"].get("input_mode", "gt") != "gt"
    ):
        raise ValueError(
            "Auto audit requires known clip boundaries and a separate GT reference scope"
        )

    policy = OutcomeGtPolicy.from_args(
        args.terminal_gt_sha256,
        args.terminal_gt_sources.split(","),
        args.terminal_gt_min_confidence,
    )
    selected = _select_gt(truth, policy.gt_sha256)
    visual, visual_sha = read_visual_labels(
        args.hitter_reference,
        {name: clip.split for name, clip in benchmark.clips.items()},
    )
    if visual_sha != args.hitter_reference_sha256:
        raise ValueError(
            "Visual hitter reference SHA-256 disagrees with --hitter-reference-sha256"
        )

    qa_ledger = project_facts(
        tables, scope, reviewed=(
            args.statistics_mode != ANNOTATED_SEQUENCE
            if args.statistics_mode is not None else None
        ),
        reviewed_gt_sha256=policy.gt_sha256, include_shot_outcomes=True,
        outcome_gt=policy,
    )
    if args.score_test is not None:
        assert hold_policy is not None
        pinned_ledger = hold_policy.training_inputs.get("ledger_sha256")
        ledger, ledger_sha = ledger_for_test_policy(
            qa_ledger, pinned_ledger,
        )
        if hold_policy.statistics_mode is None and ledger_sha != pinned_ledger:
            historical = project_facts(tables, scope, reviewed=False, frozen_policy=True)
            ledger, ledger_sha = ledger_for_test_policy(historical, pinned_ledger)
    else:
        ledger = qa_ledger
        ledger_sha = json_export_sha256(ledger.to_record())
    assessed = admissions(ledger, hold_policy) if hold_policy is not None else None
    reference_release = selected["point_outcome_gt_releases"][0]
    inputs = {
        "ledger_sha256": ledger_sha,
        "ingest": ingest_configuration(ingest),
        "reference_ingest": ingest_configuration(reference_ingest),
        "reference_ingest_run_id": truth_scope.ingest_run_id,
        "reference_match_context_id": truth_scope.match_context_id,
        "outcome_gt": policy.to_json(),
        "projects_sha256": reference_release["projects_json_sha256"],
        "serve_observations_sha256": reference_release["serve_observations_sha256"],
        "visual_hitter_sha256": visual_sha,
        "annotation_identity_sha256": benchmark.sidecars.links_sha256,
    }
    if args.score_test is None or (hold_policy is not None and hold_policy.statistics_mode is not None):
        inputs["statistics_mode"] = qa_ledger.statistics_mode
    receipt = None
    scored = DEFAULT_SCORED_SPLITS
    if args.score_test is not None:
        assert hold_policy is not None
        receipt = TestScoringReceipt.reserve(
            engine, hold_policy, args.score_test, asdict(scope), inputs
        )
        scored |= {"test"}
    ref_tables = for_scored_splits({**truth, **selected}, scored)
    target_tables = for_scored_splits(tables, scored)
    annotation = (
        None
        if any(
            row["evidence_json"].get("source") == "annotation"
            for row in ref_tables["player_identity_maps"]
        )
        else _native_identity_reference(benchmark, ref_tables["clips"])
    )
    builder = References(
        target_tables, ref_tables, visual, visual_sha, policy, annotation=annotation
    )
    refs, identity_mapping = builder.for_ledger(ledger, scored)
    target_release_id = next(
        (
            row["id"]
            for row in tables["point_outcome_gt_releases"]
            if row["gt_sha256"] == policy.gt_sha256
        ),
        None,
    )
    report, judgments = summarize(
        ledger,
        refs,
        Counter(row["split"] for row in tables["clips"]),
        scored_splits=scored,
        qa_exclusions=qa_exclusion_reasons(qa_ledger, tables, target_release_id, hold_policy),
        normalize=partial(comparison_identity_value, mapping=identity_mapping),
    )
    report.update(
        {
            "inputs": inputs,
            "reference_by_kind": REFERENCE_BY_KIND,
            "identity_mapping_fit_on_train": identity_mapping,
        }
    )
    payload = json_export_bytes(report)
    digest = sha256(payload).hexdigest()
    if args.comparison_output is not None or receipt is not None:
        assert hold_policy is not None and assessed is not None
        comparison = compare_readings(ledger, hold_policy, assessed, judgments, scored, digest)
        if receipt is not None:
            receipt.complete(report, comparison, digest)
            print(f"test_scoring_receipt={receipt.benchmark}/{receipt.input_mode}", file=sys.stderr)
        if args.comparison_output is not None:
            comparison_payload = json_export_bytes(comparison)
            args.comparison_output.write_bytes(comparison_payload)
            print(f"comparison_sha256={sha256(comparison_payload).hexdigest()}", file=sys.stderr)
    if args.scenes_output is not None:
        manifest = FileRef(
            benchmark_root / "manifest.json", benchmark.manifest_sha256
        ).read_json()
        scenes = export_scenes(
            ledger,
            judgments,
            tables,
            benchmark,
            {row["clip_id"]: row for row in manifest["clips"]},
            benchmark_root,
            data_root,
            admissions=assessed,
        )
        scenes_payload = json_export_bytes(scenes)
        args.scenes_output.write_bytes(scenes_payload)
        print(f"scenes_sha256={sha256(scenes_payload).hexdigest()}", file=sys.stderr)
    sys.stdout.buffer.write(payload)
    print(f"sha256={digest}", file=sys.stderr)
