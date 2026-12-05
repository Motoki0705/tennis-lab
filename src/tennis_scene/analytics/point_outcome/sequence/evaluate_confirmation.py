"""Evaluate whole-match confirmation on the pinned Meiji V6 observations."""

from __future__ import annotations

import pickle
import resource
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_SHA256
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
    score_match,
    summarize,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    MatchInput,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import References
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    JointGraph,
    build_graph,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import Layers
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Lattice,
    reachability,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    MeijiObservations,
    read_meiji_observations,
    read_meiji_references,
)
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import (
    CONDITIONS,
    CONTROL,
    Condition,
    prepare_condition,
    rebuild_player_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    project_player_evidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import PLAYER_PINS
from src.tennis_scene.analytics.point_outcome.sequence.rejection_budget import (
    budgeted_lattice,
)
from src.tennis_scene.analytics.point_outcome.sequence.team_statistics import (
    add_rejection_slack,
    evaluate_path_intervals,
    evaluate_team_statistics,
)
from src.utils.configuration import PathResolver
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.tennis_rules import ScoringRules

Row = dict[str, Any]


def _compact_graph(graph: JointGraph, layers: Layers) -> JointGraph:
    """Transfer only the connected support to the scoring process."""
    used = set(graph.lattice.initial)
    for layer in layers:
        for arc in layer:
            used.update((arc.before, arc.after))
    ids = {state: index for index, state in enumerate(sorted(used))}
    return replace(
        graph,
        lattice=Lattice(
            tuple(ids[state] for state in graph.lattice.initial),
            tuple(
                tuple(
                    replace(arc, before=ids[arc.before], after=ids[arc.after])
                    for arc in layer
                )
                for layer in layers
            ),
        ),
        states=tuple(graph.states[state] for state in ids),
        contexts=tuple(graph.contexts[state] for state in ids),
    )


def _infer_condition(
    root: Path,
    original: MeijiObservations,
    fixed: Row,
    case: Condition,
    mode: TerminalMode,
    destination: Path,
    rejection_slack: int,
) -> None:
    started = perf_counter()
    edited = prepare_condition(root, original, case)
    observed = edited.observed
    document = (
        fixed if case == CONTROL else rebuild_player_observations(root, observed, fixed)
    )
    release = observed.release
    players = project_player_evidence(
        document,
        observed.match,
        dataset=release.dataset_id,
        video=release.video_id,
        manifest=release.manifest_sha256,
        sums=release.sha256sums_sha256,
        condition="match_default",
    )
    graph = build_graph(observed.match, players, terminal_mode=mode)
    support = reachability(graph.lattice)
    compact = _compact_graph(graph, support.connected)
    with destination.open("wb") as stream:
        pickle.dump(compact, stream, protocol=pickle.HIGHEST_PROTOCOL)
        receipt: Row = {
            "opening": asdict(graph.opening) if graph.opening is not None else None,
            "observation_sha256": digest_json(edited.edits),
            "player_evidence_sha256": digest_json(document),
            "resources": {
                "wall_seconds": perf_counter() - started,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            },
        }
        if rejection_slack:
            budget_started = perf_counter()
            budget = budgeted_lattice(graph.lattice, max_slack=rejection_slack)
            if budget.minimum_rejections != support.rejected:
                raise ValueError("Budgeted support must reproduce the minimum rejection count")
            extended = replace(
                graph,
                lattice=budget.lattice,
                states=tuple(graph.states[state] for state, _ in budget.states),
                contexts=tuple(graph.contexts[state] for state, _ in budget.states),
            )
            with destination.with_suffix(".budget").open("wb") as budget_stream:
                pickle.dump((extended, budget), budget_stream, protocol=pickle.HIGHEST_PROTOCOL)
            receipt["rejection_slack"] = {
                "minimum_rejections": budget.minimum_rejections,
                "support_resources": {
                    "wall_seconds": perf_counter() - budget_started,
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                },
            }
        pickle.dump(receipt, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _score_condition(
    path: Path,
    match: MatchInput,
    references: References,
    splits: frozenset[str],
    reference_v1: References | None,
    team_statistics: bool,
) -> None:
    started = perf_counter()
    with path.open("rb") as stream:
        graph = pickle.load(stream)
        receipt = pickle.load(stream)
    layers = graph.lattice.layers
    receipt["splits"] = score_match(graph, layers, match, references, splits=splits)
    if reference_v1 is not None:
        prior = score_match(graph, layers, match, reference_v1, splits=splits)
        receipt["M3_v1"] = {split: prior[split]["M3"] for split in splits}
    if team_statistics:
        stats_started = perf_counter()
        stats = evaluate_team_statistics(graph, layers, match, references)
        stats["resources"] = {
            "wall_seconds": perf_counter() - stats_started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        receipt["team_statistics"] = stats
    resources = receipt["resources"]
    resources["wall_seconds"] += perf_counter() - started
    resources["peak_rss_kib"] = max(
        resources["peak_rss_kib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    with path.open("wb") as stream:
        pickle.dump(receipt, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _score_rejection_slack(
    path: Path, rules: ScoringRules, selected: tuple[bool, ...], slack: int,
) -> None:
    started = perf_counter()
    with path.with_suffix(".budget").open("rb") as stream:
        graph, budget = pickle.load(stream)
    graph = replace(graph, lattice=budget.within(slack))
    intervals = evaluate_path_intervals(graph, graph.lattice.layers, rules, selected)
    resources = {
        "wall_seconds": perf_counter() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    with path.with_suffix(".intervals").open("wb") as stream:
        pickle.dump((intervals, resources), stream, protocol=pickle.HIGHEST_PROTOCOL)


def _run_isolated(
    target: Callable[..., None], label: str, *args: Any,
) -> None:
    process = get_context("spawn").Process(target=target, args=args)
    process.start()
    try:
        process.join()
        if process.exitcode != 0:
            raise ValueError(f"{label} failed: {process.exitcode}")
    except KeyboardInterrupt:
        process.terminate()
        process.join()
        raise
    finally:
        process.close()


def _terminal_reference_summary(references: References, splits: frozenset[str]) -> Row:
    excluded = references.audit["terminal_cause_exclusions"]
    return {
        "sha256": references.audit["terminal_gt_sha256"],
        "whole_match_eligible": references.audit["known_terminal_causes"],
        "whole_match_points": len(references.points),
        "excluded": [
            {"clip_id": point.clip_id, "split": point.split, "reason": excluded[point.clip_id]}
            for point in references.points
            if point.split in splits and point.clip_id in excluded
        ],
    }


def run_evaluation(
    *,
    root: Path,
    resolver: PathResolver,
    players: Path,
    terminal_reference: tuple[Path, str],
    terminal_modes: Sequence[TerminalMode],
    requested_splits: Sequence[str],
    candidate: str,
    head: str,
    registration: str | None,
    team_statistics: bool = False,
    rejection_slack: int = 0,
) -> Row:
    if rejection_slack not in (0, 1, 2) or (rejection_slack and not team_statistics):
        raise ValueError("Rejection slack of 1 or 2 requires team statistics")
    if team_statistics and tuple(requested_splits) != ("train",):
        raise ValueError("Team statistics require exactly --split train")
    if "test" in requested_splits and registration is None:
        raise ValueError("test scoring requires a validated preregistration")
    player_pin = PLAYER_PINS["match_default"]
    fixed = read_pinned_json(players, player_pin)
    original = read_meiji_observations(root, boundaries="observed", opening="unknown")
    splits = frozenset(requested_splits)
    modes = {}
    condition_pins: dict[str, Row] = {}
    with TemporaryDirectory(prefix="tennis-confirmation-") as directory:
        for mode in terminal_modes:
            for case in CONDITIONS:
                path = Path(directory) / f"{mode}-{case.label}.pickle"
                _run_isolated(
                    _infer_condition, f"Inference for {mode}/{case.label}",
                    root, original, fixed, case, mode, path, rejection_slack,
                )
        # The pinned references are opened after all inference in the registered batch.
        references = read_meiji_references(
            root,
            original,
            resolver=resolver,
            first_server_is_a=True,
            terminal_reference=terminal_reference,
        )
        reference_v1 = None
        if references.audit["terminal_gt_sha256"] != TERMINAL_GT_SHA256:
            reference_v1 = read_meiji_references(
                root, original, resolver=resolver, first_server_is_a=True,
            )
        train = tuple(point.split == "train" for point in references.points)
        for mode in terminal_modes:
            conditions = {}
            for case in CONDITIONS:
                path = Path(directory) / f"{mode}-{case.label}.pickle"
                _run_isolated(
                    _score_condition, f"Scoring for {mode}/{case.label}",
                    path, original.match, references, splits,
                    reference_v1 if case == CONTROL else None,
                    team_statistics,
                )
                with path.open("rb") as stream:
                    receipt = pickle.load(stream)
                if rejection_slack:
                    scoring_resources = {}
                    for slack in range(1, rejection_slack + 1):
                        _run_isolated(
                            _score_rejection_slack, f"Intervals for {mode}/{case.label}/k={slack}",
                            path, original.match.setup.rules, train, slack,
                        )
                        with path.with_suffix(".intervals").open("rb") as stream:
                            intervals, resources = pickle.load(stream)
                        add_rejection_slack(receipt["team_statistics"], slack, intervals)
                        scoring_resources[str(slack)] = resources
                    receipt["rejection_slack"]["scoring_resources"] = scoring_resources
                conditions[case.label] = receipt
                pins = {
                    name: receipt[name]
                    for name in ("observation_sha256", "player_evidence_sha256")
                }
                if condition_pins.setdefault(case.label, pins) != pins:
                    raise ValueError(
                        f"Edited inputs differ between terminal modes: {case.label}"
                    )
            modes[mode] = {
                "splits": summarize(conditions, requested_splits),
                "conditions": conditions,
            }
    return {
        "schema_version": 1,
        "adoption_rule": ADOPTION_RULE,
        "candidate": candidate,
        "commit": head,
        "preregistration_sha256": registration,
        "terminal_cause_reference": _terminal_reference_summary(references, splits),
        "inputs": {
            **original.pins,
            "c16": player_pin,
            "conditions": condition_pins,
            **({"terminal_gt_v1_sha256": TERMINAL_GT_SHA256} if reference_v1 is not None else {}),
            **{
                name: references.audit[name]
                for name in (
                    "v4_manifest_sha256",
                    "projects_sha256",
                    "terminal_gt_sha256",
                    "serve_observations_sha256",
                )
            },
        },
        "modes": modes,
    }
