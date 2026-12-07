"""Run the Meiji fixed-input comparison using oracle and observed boundaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import Connection

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import (
    STATISTICS_VERSION,
    read_statistics_tables,
)
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.facts.reader import statistics_ledger
from src.tennis_scene.analytics.geometry_v4 import SPLIT_COUNTS
from src.tennis_scene.analytics.ingest.auto import read_settings
from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import POINT_RULE_SOURCE, SCORE_METRICS
from src.tennis_scene.analytics.outcome_gt.line_calls import line_call_references
from src.tennis_scene.analytics.outcome_gt.vocabulary import GT_SOURCE_KINDS
from src.tennis_scene.analytics.point_outcome.auto_score import (
    AUTO_SCORE_VERSION,
    SCORE_EVIDENCE,
)
from src.tennis_scene.analytics.statistics import (
    Cell,
    aggregate_cells,
    aggregate_statistics,
)
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_scene.analytics.statistics_inputs import StatisticsInput
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.visual_labels import read_visual_labels
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

from .components import (
    bind_hitter_labels,
    event_accuracy,
    hitter_accuracy,
    identity_accuracy,
    line_accuracy,
    point_score_accuracy,
    score_ledger_holds,
)
from .hitter import common_test_hitters, compare_hitters
from .inputs import (
    CONTACT_TOLERANCE_FRAMES,
    DATASET,
    VIDEO,
    FrozenRelease,
    match_contacts,
    validate_match_format,
    validate_match_rules,
)
from .report import cell_counts, changes, compare_cells, index_cells
from .substitutions import (
    AUTOMATIC,
    REFERENCE,
    SubstitutionPolicy,
    Substitutions,
    replay_annotation,
    substitution_paths,
)

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.analytics.comparison",
    fields=(
        BoundaryPathField(
            "release_root", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
            must_exist=True, allow_role_root=True,
        ),
        BoundaryPathField(
            "match_settings", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
            must_exist=True, allow_role_root=True,
        ),
        BoundaryPathField(
            "hitter_reference", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
            must_exist=True, allow_role_root=True,
        ),
    ),
)


def _scope(
    connection: Connection,
    args: argparse.Namespace,
    mode: str,
    outcome_gt: OutcomeGtPolicy | None,
    release: FrozenRelease,
    *,
    oracle: bool = True,
) -> tuple[Tables, InputPolicy]:
    sources = None
    if mode == "hybrid":
        sources = dict(InputPolicy.for_mode("gt", outcome_gt=outcome_gt).sources)
        sources["player_id"] = ("auto_link",)
    tables, policy = read_statistics_tables(
        connection,
        getattr(args, f"{mode}_context") if oracle else args.observed_context,
        args.owner_team,
        mode,
        sources,
        outcome_gt,
        release.manifest_sha256,
    )
    release.validate(tables, policy, oracle=oracle)
    for name in ("team_pair_assignments", "player_identity_maps"):
        if not tables[name] or any(
            row["evidence_json"].get("benchmark_manifest_sha256")
            != release.manifest_sha256
            for row in tables[name]
        ):
            raise ValueError(
                f"{mode}: {name} does not cover the pinned identity release"
            )
    return tables, policy


def _scope_statistics(
    tables: Tables, policy: InputPolicy, generation: str,
) -> tuple[StatisticsInput, list[Cell]]:
    return aggregate_statistics(
        tables, generation=generation, input_policy=policy,
        ledger=statistics_ledger(tables, policy),
    )


def _benchmark_observed(
    gt: Tables,
    observed: Tables,
    policy: InputPolicy,
    outcome_gt: OutcomeGtPolicy,
) -> Row:
    [run] = observed["ingest_runs"]
    _, cells = _scope_statistics(observed, policy, "benchmark_observed")
    score_index = index_cells(
        [cell for cell in cells if cell.record.metric_id in SCORE_METRICS],
        observed,
        oracle=False,
    )
    return {
        "dataset_id": DATASET,
        "video_id": VIDEO,
        "manifest_sha256": run["v4_manifest_sha256"],
        "clip_count": len(observed["clips"]),
        "input_policy": policy.to_record(),
        "score_reconstruction": run["summary_json"][SCORE_EVIDENCE],
        "point_and_score": point_score_accuracy(
            gt, observed, outcome_gt, boundaries="observed"
        ),
        "score_ledger": score_ledger_holds(observed),
        "score_cell_counts": cell_counts(score_index),
    }


def run(
    connection: Connection, args: argparse.Namespace, release: FrozenRelease
) -> Row:
    outcome_gt = OutcomeGtPolicy(
        sha256_value(args.terminal_gt_sha256, "terminal-gt-sha256"),
        GT_SOURCE_KINDS,
        "high",
    )
    if (
        len(
            {
                args.gt_context,
                args.hybrid_context,
                args.auto_context,
                args.observed_context,
            }
        )
        != 4
    ):
        raise ValueError("The comparison requires four distinct scopes")
    # Load Auto with its ordinary policy and no GT tables or joins.
    auto, auto_policy = _scope(connection, args, "auto", None, release)
    observed, observed_policy = _scope(
        connection, args, "auto", None, release, oracle=False
    )
    gt, gt_policy = _scope(connection, args, "gt", outcome_gt, release)
    hybrid, hybrid_policy = _scope(connection, args, "hybrid", outcome_gt, release)
    settings = read_settings(args.match_settings)
    settings_pin = sha256_value(args.match_settings_sha256, "match-settings-sha256")
    [auto_run] = auto["ingest_runs"]
    [gt_run] = gt["ingest_runs"]
    [hybrid_run] = hybrid["ingest_runs"]
    [observed_run] = observed["ingest_runs"]
    summary = auto_run["summary_json"]
    observed_summary = observed_run["summary_json"]
    if (
        settings_pin != settings.sha256
        or settings_pin != summary["match_settings_sha256"]
        or summary[SCORE_EVIDENCE]["estimator_version"] != AUTO_SCORE_VERSION
        or auto_policy.sources["events"] != ("rule",)
        or observed_policy.sources["events"] != auto_policy.sources["events"]
        or any(
            observed_summary[key] != summary[key]
            for key in (
                "match_settings_sha256",
                "identity_links_sha256",
                "streams",
                SCORE_EVIDENCE,
            )
        )
        or hybrid_run["summary_json"].get("identity_links_sha256")
        != summary.get("identity_links_sha256")
        or gt_run["projects_json_sha256"] != hybrid_run["projects_json_sha256"]
        or gt_run["manual_supplement_sha256"] != hybrid_run["manual_supplement_sha256"]
    ):
        raise ValueError("Ingest scopes disagree with the comparison pins or versions")
    for name, tables in (
        ("gt", gt), ("hybrid", hybrid), ("auto", auto), ("observed", observed)
    ):
        validate_match_format(tables, settings.match_format, scope=name)
        validate_match_rules(tables, settings.match)
    for tables in (gt, hybrid):
        if any(
            row["score_status"] != "confirmed" or row["match_point_key"] is None
            for row in tables["points"]
        ):
            raise ValueError(
                "The fixed reference requires a confirmed score and point identity in each clip"
            )
        first_clip = min(tables["clips"], key=lambda row: row["global_start_sec"])
        opening = next(
            row for row in tables["points"] if row["clip_id"] == first_clip["id"]
        )
        if opening["score_before_json"] != settings.initial_score:
            raise ValueError(
                "The oracle scope and explicit match settings start from different scores"
            )
    matches = match_contacts(gt, auto)
    identity_map, identities = identity_accuracy(gt, auto)
    # The Hybrid sidecars must use the same global ID names as the Auto scope.
    hybrid_map, hybrid_identities = identity_accuracy(gt, hybrid)
    if identity_map != hybrid_map:
        raise ValueError("Hybrid and Auto use different anonymous ID alignments")

    mode_inputs = {
        "gt": (gt, gt_policy),
        "hybrid": (hybrid, hybrid_policy),
        "auto": (auto, auto_policy),
    }
    indexes, bound = {}, {}
    for mode, (tables, policy) in mode_inputs.items():
        data, cells = _scope_statistics(tables, policy, "oracle")
        bound[mode] = data
        indexes[mode] = index_cells(
            cells, tables, player_map=None if mode == "gt" else identity_map
        )

    subs = Substitutions(
        gt,
        auto,
        gt_policy,
        settings,
        matches,
        replay_annotation(release, gt, auto, settings),
        bound["gt"],
    )
    variants: dict[SubstitutionPolicy, tuple[dict[str, dict[str, Row]], Row]] = {
        REFERENCE: (indexes["gt"], {}),
        AUTOMATIC: (indexes["auto"], {}),
    }
    paths, substitution_indexes = {}, {}
    for direction, steps in substitution_paths().items():
        path, before = [], None
        for step, (part, policy) in enumerate(steps):
            if policy not in variants:
                tables, data, evidence = subs.build(policy)
                cells = aggregate_cells(
                    tables,
                    data,
                    scope={},
                    reference=False,
                    inferred_point_reference=policy.point_result == POINT_RULE_SOURCE,
                )
                variants[policy] = (
                    index_cells(
                        cells,
                        tables,
                        player_map=identity_map
                        if policy.player_id == "auto_link"
                        else None,
                    ),
                    evidence,
                )
            index, evidence = variants[policy]
            case = f"{direction}.{step}"
            substitution_indexes[case] = index
            counts: Row | None
            population_changes: list[Row]
            counts, population_changes = (
                changes(before, index) if before is not None else (None, [])
            )
            path.append(
                {
                    "case": case,
                    "changed_component": part,
                    "input_policy": policy.to_record(gt_policy),
                    "cell_counts": cell_counts(index),
                    **evidence,
                    "changes_from_previous": counts,
                    "population_changes_from_previous": population_changes,
                }
            )
            before = index
        paths[direction] = path

    labels, label_pin = read_visual_labels(
        args.hitter_reference, {key: row[0] for key, row in release.timeline.items()}
    )
    if label_pin != sha256_value(
        args.hitter_reference_sha256, "hitter-reference-sha256"
    ):
        raise ValueError("Hitter reference SHA-256 mismatch")
    line_refs, _ = line_call_references(gt, outcome_gt)
    labeled_shots = bind_hitter_labels(gt, labels)
    gt_hitters, auto_hitters, eligible = common_test_hitters(labeled_shots, matches)
    return {
        "report_version": "analytics.comparison.v3",
        "statistics_version": STATISTICS_VERSION,
        "oracle": {
            "dataset_id": DATASET,
            "video_id": VIDEO,
            "manifest_sha256": release.manifest_sha256,
            "match_settings_sha256": settings_pin,
            "match_format": settings.match_format,
            "projects_json_sha256": gt_run["projects_json_sha256"],
            "terminal_gt_policy": outcome_gt.to_json(),
            "identity_links_sha256": summary["identity_links_sha256"],
            "score_reconstruction": summary[SCORE_EVIDENCE],
            "score_ledger": score_ledger_holds(auto),
            "auto_score_cell_counts": cell_counts(
                {metric: indexes["auto"][metric] for metric in SCORE_METRICS}
            ),
            "clip_count": len(release.timeline),
            "splits": SPLIT_COUNTS,
            "inputs": {
                mode: policy.to_record() for mode, (_, policy) in mode_inputs.items()
            },
            "cell_counts": {
                mode: cell_counts(index) for mode, index in indexes.items()
            },
            **compare_cells(indexes),
            "component_accuracy": {
                "hitter_reference_sha256": label_pin,
                "contact_match_tolerance_frames": CONTACT_TOLERANCE_FRAMES,
                "events": event_accuracy(gt, auto, matches),
                "hitter": hitter_accuracy(gt, auto, matches, labeled_shots),
                "identity": {
                    "auto": identities,
                    "hybrid": hybrid_identities,
                    "auto_to_reference_train_mapping": identity_map,
                },
                "line_call": {
                    "annotated_events": line_accuracy(line_refs, None, bound["gt"]),
                    "rule_events": line_accuracy(line_refs, matches, bound["auto"]),
                },
                "point_and_score": point_score_accuracy(
                    gt, auto, outcome_gt, boundaries="oracle_clip"
                ),
            },
            "substitutions": {
                "hitter": {
                    "split": "test",
                    "eligible_visually_labeled_shots": eligible,
                    "matched_shots": len(gt_hitters),
                    "gt_to_auto": compare_hitters(
                        gt, bound["gt"], gt_hitters, gt_policy, before="visual"
                    ),
                    "auto_to_gt": compare_hitters(
                        auto, bound["auto"], auto_hitters, auto_policy,
                        before="rule", player_map=identity_map,
                    ),
                },
                "paths": paths,
                **compare_cells(substitution_indexes),
            },
        },
        "benchmark_observed": _benchmark_observed(
            gt, observed, observed_policy, outcome_gt
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in PATH_BOUNDARY.fields:
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=Path, required=True)
    for arg in (
        "manifest-sha256",
        "match-settings-sha256",
        "hitter-reference-sha256",
        "terminal-gt-sha256",
    ):
        parser.add_argument(f"--{arg}", required=True)
    for arg in (
        "gt-context",
        "hybrid-context",
        "auto-context",
        "observed-context",
        "owner-team",
    ):
        parser.add_argument(f"--{arg}", required=True, type=int)
    args = parser.parse_args()
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=PROJECT_ROOT,
        checkpoint_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT,
        output_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    paths = PATH_BOUNDARY.validate(
        {
            field.name: getattr(args, field.name).expanduser().resolve()
            for field in PATH_BOUNDARY.fields
        },
        resolver=PathResolver(roots),
        independent_artifact_inputs=True,
    )
    for field in PATH_BOUNDARY.fields:
        setattr(args, field.name, paths.declared(field.name).path)
    release = FrozenRelease.read(args.release_root, args.manifest_sha256)
    engine = analytics_engine()
    try:
        with engine.connect() as connection:
            connection.execution_options(isolation_level="REPEATABLE READ")
            write_json(sys.stdout, run(connection, args, release))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
