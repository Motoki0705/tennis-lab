"""Evaluate whole-match confirmation on the pinned Meiji V6 observations."""

from __future__ import annotations

import argparse
import json
import pickle
import resource
from collections.abc import Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from src.tennis_scene.analytics.ingest.input_files import json_object, sha256_value
from src.tennis_scene.analytics.ingest.v4_reader import SPLITS
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
    compare_reports,
    score_match,
    summarize,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    TerminalMode,
)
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
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.paths import PROJECT_ROOT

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


def _registration(path: Path | None, candidate: str, head: str) -> str:
    if path is None:
        raise ValueError("test scoring requires an explicit --preregistration file")
    raw = path.read_bytes()
    registration = json_object(raw, "preregistration")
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


def _run(args: argparse.Namespace, head: str, registration: str | None) -> Row:
    data_root: Path = args.data_root.resolve(strict=True)
    root = data_root / "tennis_multiview/processed/meiji_4cam"
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=data_root,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )
    player_pin = PLAYER_PINS["match_default"]
    fixed = read_pinned_json(args.players, player_pin)
    original = read_meiji_observations(root, boundaries="observed", opening="unknown")
    splits = frozenset(args.split)
    modes = {}
    condition_pins: dict[str, Row] = {}
    context = get_context("spawn")
    with TemporaryDirectory(prefix="tennis-confirmation-") as directory:
        for mode in args.terminal_mode:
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
            terminal_reference=(
                args.terminal_reference,
                args.terminal_reference_sha256,
            ),
        )
        for mode in args.terminal_mode:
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
                "splits": summarize(conditions, args.split),
                "conditions": conditions,
            }
    return {
        "schema_version": 1,
        "adoption_rule": ADOPTION_RULE,
        "candidate": args.candidate,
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser(
        "evaluate", help="infer the full match and score the requested splits"
    )
    evaluate.add_argument(
        "--terminal-mode", choices=TERMINAL_MODES, action="append", required=True
    )
    evaluate.add_argument("--split", choices=SPLITS, action="append", required=True)
    evaluate.add_argument("--candidate", required=True)
    evaluate.add_argument("--players", required=True, type=Path)
    evaluate.add_argument("--terminal-reference", required=True, type=Path)
    evaluate.add_argument("--terminal-reference-sha256", required=True)
    evaluate.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    evaluate.add_argument("--preregistration", type=Path)
    compare = commands.add_parser(
        "compare", help="compare already scored baseline and candidate reports"
    )
    compare.add_argument("--baseline", required=True, type=Path)
    compare.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            report = compare_reports(
                json_object(args.baseline.read_bytes(), "baseline report"),
                json_object(args.candidate.read_bytes(), "candidate report"),
            )
        else:
            if len(set(args.split)) != len(args.split) or len(
                set(args.terminal_mode)
            ) != len(args.terminal_mode):
                raise ValueError("List each split and terminal mode once")
            sha256_value(args.terminal_reference_sha256, "terminal reference SHA-256")
            if not args.candidate.strip():
                raise ValueError("Candidate identifier must be nonempty")
            head = source_commit()
            registration = (
                _registration(args.preregistration, args.candidate, head)
                if "test" in args.split
                else None
            )
            report = _run(args, head, registration)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
