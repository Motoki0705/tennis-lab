"""Evaluate whole-match confirmation on pinned match observations."""

from __future__ import annotations

import pickle
import resource
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from src.tennis_scene.analytics.export import json_export_sha256
from src.tennis_scene.analytics.ingest.annotation import SPLITS
from src.tennis_scene.analytics.ingest.input_files import json_object
from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.player_observations.inputs import FrozenInputs
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
    score_match,
    summarize,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    MatchInput,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import References
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    JointGraph,
    OnePointPerClipError,
    build_graph,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import Layers
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Lattice,
    reachability,
)
from src.tennis_scene.analytics.point_outcome.sequence.match import (
    MatchObservations,
    read_match_observations,
    read_match_references,
)
from src.tennis_scene.analytics.point_outcome.sequence.opening import first_server_as_a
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
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    ONE_POINT_PER_CLIP_INFEASIBLE,
    SequenceRules,
    sequence_rule_settings,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import PathResolver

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
    original: MatchObservations,
    fixed: Row,
    case: Condition,
    mode: TerminalMode,
    destination: Path,
    sequence_rules: SequenceRules,
) -> None:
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
    match, opening = first_server_as_a(observed.match, sequence_rules=sequence_rules)
    hold = {}
    try:
        graph = build_graph(
            match, players, terminal_mode=mode, sequence_rules=sequence_rules
        )
    except OnePointPerClipError as error:
        # Retain a scoring window for every clip. An empty support carries no
        # candidate facts and cannot link any of the reference transitions.
        windows = tuple((i, i + 1) for i in range(len(match.clips)))
        compact = JointGraph(
            lattice=Lattice((), ((),) * (len(windows) + 1)),
            states=(),
            contexts=(),
            choices=(),
            window_layers=windows,
            local_seconds=0.0,
            graph_seconds=0.0,
        )
        opening = None
        hold = {"hold_reason": ONE_POINT_PER_CLIP_INFEASIBLE, "hold_detail": str(error)}
    else:
        support = reachability(graph.lattice)
        compact = _compact_graph(graph, support.connected)
    with destination.open("wb") as stream:
        pickle.dump(compact, stream, protocol=pickle.HIGHEST_PROTOCOL)
        pickle.dump(
            {
                **hold,
                "opening": asdict(opening) if opening is not None else None,
                "observation_sha256": digest_json(edited.edits),
                "player_evidence_sha256": digest_json(document),
                "resources": {
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                },
            },
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def _score_condition(
    path: Path,
    match: MatchInput,
    references: References,
    splits: frozenset[str],
    review_baseline: References | None,
) -> None:
    with path.open("rb") as stream:
        graph = pickle.load(stream)
        receipt = pickle.load(stream)
    layers = graph.lattice.layers
    scores, point_status = score_match(graph, layers, match, references, splits=splits)
    if reason := receipt.get("hold_reason"):
        for row in point_status:
            row["holds"] = [reason]
    receipt["splits"] = scores
    receipt["point_status"] = point_status
    if review_baseline is not None:
        prior, _ = score_match(graph, layers, match, review_baseline, splits=splits)
        receipt["M3_review_baseline"] = {split: prior[split]["M3"] for split in splits}
    resources = receipt["resources"]
    resources["peak_rss_kib"] = max(
        resources["peak_rss_kib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    with path.open("wb") as stream:
        pickle.dump(receipt, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _run_isolated(
    target: Callable[..., None], label: str, *args: Any,
) -> float:
    started = perf_counter()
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
    return perf_counter() - started


def _registration(
    path: Path | None, candidate: str, head: str, sequence_rules: SequenceRules
) -> str:
    if not isinstance(path, Path) or not path.is_file():
        raise ValueError("test scoring requires an explicit --preregistration file")
    raw = path.read_bytes()
    try:
        registration = json_object(raw, "preregistration")
    except ValueError as error:
        raise ValueError("Invalid preregistration JSON") from error
    expected = {
        "schema_version": 2,
        "candidate": candidate,
        "commit": head,
        "adoption_rule": ADOPTION_RULE,
        "sequence_rules": sequence_rules,
    }
    if registration != expected or type(registration["schema_version"]) is not int:
        raise ValueError(
            "Preregistration must use schema version 2 and match the candidate, "
            "full HEAD, adoption rule and sequence rules"
        )
    return sha256(raw).hexdigest()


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


def _load_player_document(root: Path, manifest_sha256: str) -> Row:
    frozen = FrozenInputs.read(root, manifest_sha256)
    document: Row = build_observations(frozen, frozen.identity("match_default"), opening_a_end=1)
    return document


def run_evaluation(
    *,
    root: Path,
    resolver: PathResolver,
    terminal_reference_sha256: str,
    terminal_modes: Sequence[TerminalMode],
    requested_splits: Sequence[str],
    candidate: str,
    preregistration: Path | None = None,
    sequence_rules: SequenceRules,
) -> Row:
    splits = frozenset(requested_splits)
    modes_requested = frozenset(terminal_modes)
    if (
        not splits
        or not modes_requested
        or not splits.issubset(SPLITS)
        or not modes_requested.issubset(TERMINAL_MODES)
        or len(splits) != len(requested_splits)
        or len(modes_requested) != len(terminal_modes)
    ):
        raise ValueError("List each requested split and terminal mode explicitly once")
    if not candidate.strip():
        raise ValueError("Candidate identifier must be nonempty")
    rule_settings = sequence_rule_settings(sequence_rules)
    head = source_commit()
    registration = (
        _registration(preregistration, candidate, head, sequence_rules)
        if "test" in splits
        else None
    )

    started = perf_counter()
    original = read_match_observations(root, boundaries="observed", opening="unknown")
    fixed = _load_player_document(root, original.release.manifest_sha256)
    player_pin = json_export_sha256(fixed)
    observation_load_seconds = perf_counter() - started
    modes = {}
    condition_pins: dict[str, Row] = {}
    inference_seconds = {}
    with TemporaryDirectory(prefix="tennis-confirmation-") as directory:
        for mode in terminal_modes:
            for case in CONDITIONS:
                path = Path(directory) / f"{mode}-{case.label}.pickle"
                inference_seconds[mode, case.label] = _run_isolated(
                    _infer_condition, f"Inference for {mode}/{case.label}",
                    root, original, fixed, case, mode, path, sequence_rules,
                )
        # The pinned references are opened after all inference in the registered batch.
        started = perf_counter()
        references = read_match_references(
            root,
            original,
            resolver=resolver,
            first_server_is_a=True,
            terminal_reference_sha256=terminal_reference_sha256,
        )
        review_baseline = read_match_references(
            root, original, resolver=resolver, first_server_is_a=True, through_review=1,
        )
        reference_load_seconds = perf_counter() - started
        for mode in terminal_modes:
            conditions = {}
            for case in CONDITIONS:
                path = Path(directory) / f"{mode}-{case.label}.pickle"
                scoring_seconds = _run_isolated(
                    _score_condition, f"Scoring for {mode}/{case.label}",
                    path, original.match, references, splits,
                    review_baseline if case == CONTROL else None,
                )
                with path.open("rb") as stream:
                    receipt = pickle.load(stream)
                receipt["resources"]["wall_seconds"] = (
                    inference_seconds[mode, case.label] + scoring_seconds
                )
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
        "sequence_rules": sequence_rules,
        "sequence_rule_settings": rule_settings,
        "commit": head,
        "preregistration_sha256": registration,
        "resources": {
            "observation_load_seconds": observation_load_seconds,
            "reference_load_seconds": reference_load_seconds,
        },
        "terminal_cause_reference": _terminal_reference_summary(references, splits),
        "inputs": {
            **original.pins,
            "c16": player_pin,
            "conditions": condition_pins,
            "terminal_gt_initial_review_sha256": review_baseline.audit["terminal_gt_sha256"],
            **{
                name: references.audit[name]
                for name in (
                    "reconstruction_manifest_sha256",
                    "evaluation_splits_sha256",
                    "projects_sha256",
                    "terminal_gt_sha256",
                    "serve_observations_sha256",
                )
            },
        },
        "modes": modes,
    }
