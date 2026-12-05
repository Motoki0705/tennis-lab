"""Evaluate whole-match confirmation on the pinned Meiji V6 observations."""

from __future__ import annotations

import pickle
import resource
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.ingest.input_files import json_object
from src.tennis_scene.analytics.ingest.v4_reader import SPLITS
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_SHA256
from src.tennis_scene.analytics.point_outcome.contact_timing import (
    CONTACT_TIME_ORDER_UNRESOLVED,
)
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.rules import court_side
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
    score_match,
    summarize,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    CLIP_POLICIES,
    TERMINAL_MODES,
    ClipPolicy,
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
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    MeijiObservations,
    read_meiji_observations,
    read_meiji_references,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    resolve_clip_timing,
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
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import PathResolver
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.tennis_scoring import CourtEnd, ScoreCount

Row = dict[str, Any]
ONE_POINT_PER_CLIP_INFEASIBLE = "one_point_per_clip_infeasible"


@dataclass(frozen=True, slots=True)
class OpeningEnd:
    end: CourtEnd | None
    source_event_id: str | None = None
    hold_reason: str | None = None


def _opening_end(observed: MatchInput) -> OpeningEnd:
    first = observed.clips[0]
    if observed.contact_time_radius is not None:
        first = resolve_clip_timing(first, observed.contact_time_radius)
    shot = next(
        (event for event in first.events if event.in_point and event.kind == "shot"),
        None,
    )
    if shot is None or shot.subtype not in SERVE_SUBTYPES:
        return OpeningEnd(None, hold_reason="opening_serve_unobserved")
    if shot.source_event_id in first.ambiguous_order:
        return OpeningEnd(None, shot.source_event_id, CONTACT_TIME_ORDER_UNRESOLVED)
    coverage = first.track.event_coverage
    timing = first.timing.get(shot.source_event_id)
    latest = timing.admissible[1] if timing is not None else shot.frame
    if coverage is not None and not coverage[:latest].all():
        return OpeningEnd(None, shot.source_event_id, "opening_serve_lead_in_unobserved")
    end = court_side(shot.court_side)
    evidence = FlightEvidence(
        first.track,
        (shot,),
        observed.profile,
        corroborate=shot.status == "probable",
        interval_timing=timing is not None,
    )
    if (
        end is None
        or not evidence.contact_is_supported(shot)
        or not evidence.covers(*evidence.window(shot))
    ):
        return OpeningEnd(None, shot.source_event_id, "opening_serve_end_unobserved")
    return OpeningEnd(end, shot.source_event_id)


def _research_opening(observed: MatchInput) -> tuple[MatchInput, OpeningEnd | None]:
    """Name the first serving team A for the research match starting at 0–0."""
    if any(item.count != ScoreCount() for item in observed.setup.initial):
        return observed, None
    opening = _opening_end(observed)
    setup = replace(
        observed.setup,
        initial=tuple(
            replace(item, first_server="A", team_a_end=opening.end)
            for item in observed.setup.initial
        ),
    )
    return replace(observed, setup=setup), opening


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
    clip_policy: ClipPolicy,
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
    research_match, opening = _research_opening(observed.match)
    hold = {}
    try:
        graph = build_graph(
            research_match, players, terminal_mode=mode, clip_policy=clip_policy
        )
    except OnePointPerClipError as error:
        # Retain a scoring window for every clip. An empty support carries no
        # candidate facts and cannot link any of the reference transitions.
        windows = tuple((i, i + 1) for i in range(len(research_match.clips)))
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
    reference_v1: References | None,
) -> None:
    with path.open("rb") as stream:
        graph = pickle.load(stream)
        receipt = pickle.load(stream)
    layers = graph.lattice.layers
    receipt["splits"] = score_match(graph, layers, match, references, splits=splits)
    if reference_v1 is not None:
        prior = score_match(graph, layers, match, reference_v1, splits=splits)
        receipt["M3_v1"] = {split: prior[split]["M3"] for split in splits}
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


def _registration(path: Path | None, candidate: str, head: str) -> str:
    if not isinstance(path, Path) or not path.is_file():
        raise ValueError("test scoring requires an explicit --preregistration file")
    raw = path.read_bytes()
    try:
        registration = json_object(raw, "preregistration")
    except ValueError as error:
        raise ValueError("Invalid preregistration JSON") from error
    expected = {
        "schema_version": 1,
        "candidate": candidate,
        "commit": head,
        "adoption_rule": ADOPTION_RULE,
    }
    if registration != expected or type(registration["schema_version"]) is not int:
        raise ValueError(
            "Preregistration must match the candidate, full HEAD and adoption rule"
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


def run_evaluation(
    *,
    root: Path,
    resolver: PathResolver,
    players: Path,
    terminal_reference: tuple[Path, str],
    terminal_modes: Sequence[TerminalMode],
    requested_splits: Sequence[str],
    candidate: str,
    preregistration: Path | None = None,
    clip_policy: ClipPolicy = "variable_points",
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
    if clip_policy not in CLIP_POLICIES:
        raise ValueError("Unknown clip scoring policy")
    head = source_commit()
    registration = (
        _registration(preregistration, candidate, head) if "test" in splits else None
    )

    started = perf_counter()
    player_pin = PLAYER_PINS["match_default"]
    fixed = read_pinned_json(players, player_pin)
    original = read_meiji_observations(root, boundaries="observed", opening="unknown")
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
                    root, original, fixed, case, mode, path, clip_policy,
                )
        # The pinned references are opened after all inference in the registered batch.
        started = perf_counter()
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
        reference_load_seconds = perf_counter() - started
        for mode in terminal_modes:
            conditions = {}
            for case in CONDITIONS:
                path = Path(directory) / f"{mode}-{case.label}.pickle"
                scoring_seconds = _run_isolated(
                    _score_condition, f"Scoring for {mode}/{case.label}",
                    path, original.match, references, splits,
                    reference_v1 if case == CONTROL else None,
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
        "clip_policy": clip_policy,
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
