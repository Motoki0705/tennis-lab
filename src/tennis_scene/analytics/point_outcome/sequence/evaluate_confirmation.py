"""Evaluate whole-match confirmation on the pinned Meiji V6 observations."""

from __future__ import annotations

import pickle
import resource
from collections.abc import Sequence
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
    score_match,
    summarize,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TerminalMode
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
from src.utils.configuration import PathResolver
from src.utils.inference_benchmark_inputs import read_pinned_json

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
        pickle.dump(
            (
                compact,
                {
                    "opening": asdict(graph.opening)
                    if graph.opening is not None
                    else None,
                    "observation_sha256": digest_json(edited.edits),
                    "player_evidence_sha256": digest_json(document),
                    "resources": {
                        "wall_seconds": perf_counter() - started,
                        "peak_rss_kib": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                    },
                },
            ),
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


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
) -> Row:
    if "test" in requested_splits and registration is None:
        raise ValueError("test scoring requires a validated preregistration")
    player_pin = PLAYER_PINS["match_default"]
    fixed = read_pinned_json(players, player_pin)
    original = read_meiji_observations(root, boundaries="observed", opening="unknown")
    splits = frozenset(requested_splits)
    modes = {}
    condition_pins: dict[str, Row] = {}
    context = get_context("spawn")
    with TemporaryDirectory(prefix="tennis-confirmation-") as directory:
        for mode in terminal_modes:
            for case in CONDITIONS:
                path = Path(directory) / f"{mode}-{case.label}.pickle"
                process = context.Process(
                    target=_infer_condition,
                    args=(root, original, fixed, case, mode, path),
                )
                process.start()
                try:
                    process.join()
                    if process.exitcode != 0:
                        raise ValueError(
                            f"Inference failed for {mode}/{case.label}: {process.exitcode}"
                        )
                except KeyboardInterrupt:
                    process.terminate()
                    process.join()
                    raise
                finally:
                    process.close()
        # The pinned reference is opened once per registered batch, after inference.
        references = read_meiji_references(
            root,
            original,
            resolver=resolver,
            first_server_is_a=True,
            terminal_reference=terminal_reference,
        )
        for mode in terminal_modes:
            conditions = {}
            for case in CONDITIONS:
                path = Path(directory) / f"{mode}-{case.label}.pickle"
                with path.open("rb") as stream:
                    graph, receipt = pickle.load(stream)
                start = perf_counter()
                receipt["splits"] = score_match(
                    graph,
                    graph.lattice.layers,
                    original.match,
                    references,
                    splits=splits,
                )
                resources = receipt["resources"]
                resources["wall_seconds"] += perf_counter() - start
                resources["peak_rss_kib"] = max(
                    resources["peak_rss_kib"],
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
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
        "commit": head,
        "preregistration_sha256": registration,
        "inputs": {
            **original.pins,
            "c16": player_pin,
            "conditions": condition_pins,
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
