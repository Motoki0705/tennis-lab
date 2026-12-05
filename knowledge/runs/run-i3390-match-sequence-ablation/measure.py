"""Infer and score one ablation condition on the pinned Meiji chronology."""

from __future__ import annotations

import argparse
import json
import resource
import signal
import sys
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import monotonic, perf_counter, process_time
from typing import Any

from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_baseline
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    evaluate_prediction,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import build_graph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    evaluate_joint,
    weighted_diagnostics,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    reachability,
    weighted_paths,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    read_meiji_references,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT

from .conditions import C18, CONDITIONS, load_condition
from .report import FACT_STATUS, diagnostic_connections

HERE = Path(__file__).resolve().parent
HISTORICAL = HERE.with_name("run-i3353-match-sequence")
STABLE = import_module("knowledge.runs.run-i3353-match-sequence.compare_reproduction")
WEIGHTS = (0.5, 2.0)
DEVELOPMENT = frozenset(("train", "val"))
REFERENCE_PINS = {
    "v4_manifest_sha256": "8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c",
    "projects_sha256": "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0",
    "terminal_gt_sha256": "6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02",
    "serve_observations_sha256": "95e39faefa2e6b18fde183207805982e4cede751216139303ddc4848dbb177b1",
}
CONDITION_SECONDS = 120
MEMORY_KIB = 3 * 1024**2


class Budget:
    def __init__(self, started: float) -> None:
        self.started = started
        self.arcs = self.states = 0

    def receipt(self) -> dict[str, int | float]:
        return {
            "wall_seconds": monotonic() - self.started,
            "cpu_seconds": process_time(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "arcs": self.arcs,
            "states": self.states,
        }

    def check(self, arcs: int, states: int) -> None:
        self.arcs, self.states = arcs, states
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MEMORY_KIB:
            self.interrupt()

    def interrupt(self, *_event: object) -> None:
        raise RuntimeError(f"Condition budget exceeded: {self.receipt()}")


def check_control(
    report: dict[str, Any], references: dict[str, Any], final: bool
) -> str:
    """Verify the full C18 comparison report by its published normalized digest."""

    def c18_method(method: dict[str, Any]) -> dict[str, Any]:
        return {
            **method,
            "rows": [
                {key: value for key, value in row.items() if key not in FACT_STATUS}
                for row in method["rows"]
            ],
        }

    baseline = report["baseline"]
    forward, connected = (
        c18_method(report[method]) for method in ("forward", "connected")
    )
    historical = {
        "schema": "meiji_joint_sequence_comparison.v1",
        "plan_commit": C18.PLAN_COMMIT,
        "condition": {
            "boundaries": "observed",
            "opening": "unknown",
            "identity": "match_default",
            "events": "detailed_annotations",
            "rules": "jsta-2021.v1",
        },
        "scope": "final" if final else "development",
        "input_sha256": report["input_sha256"],
        **({"reference_audit": references} if final else {}),
        "baseline": baseline,
        "forward_dp": forward,
        "connected_dp": connected,
        "weighted": report["weighted"],
        "adoption": {
            split: C18._criteria(baseline, forward, connected, split)
            for split in (("val", "test") if final else ("val",))
        },
        "graph": report["graph"],
        "execution": report["execution"],
    }
    data = json.dumps(
        STABLE.stable_report(historical),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = sha256(data.encode()).hexdigest()
    file = "final/observed-unknown-match_default.json" if final else "development.json"
    expected = json.loads((HISTORICAL / "receipts-after-review.json").read_text())[
        "files"
    ][file]["stable_sha256"]
    if digest != expected:
        raise ValueError(
            f"C18 {file} output differs after normalization: {digest} != {expected}"
        )
    return digest


def measure(
    dataset: Path,
    players: Path,
    pins: dict[str, str],
    name: str,
    budget: Budget,
    *,
    final: bool,
    frozen_inputs: dict[str, str] | None,
    reference_pins: dict[str, str],
) -> dict[str, Any]:
    condition = CONDITIONS[name]
    observed, evidence = load_condition(dataset, condition, players, pins)
    if final and observed.pins != frozen_inputs:
        raise ValueError(
            f"{name}: configured inputs differ from the frozen development run"
        )
    match = observed.match
    baseline = infer_baseline(match)
    graph = build_graph(
        match,
        evidence,
        terminal_mode="unconstrained",
        sequence_rules="legacy",
        check_budget=budget.check,
        relaxed_constraint=condition.relaxed_constraint,
    )
    support = reachability(graph.lattice)
    forward = support.through_windows(graph.window_layers)
    unfiltered = reachability(graph.lattice, rules_only=True).connected
    outputs = []
    for player_weight, repair_weight in (
        C18.GRID if name == "wrists-auto" and not final else (WEIGHTS,)
    ):
        start = perf_counter()
        paths = weighted_paths(
            graph.lattice, support, players=player_weight, repairs=repair_weight
        )
        outputs.append((player_weight, repair_weight, paths, perf_counter() - start))
    splits = None if final else DEVELOPMENT
    clips = {
        clip.clip_id
        for clip in observed.release.clips
        if final or clip.split in DEVELOPMENT
    }
    joins = diagnostic_connections(graph, support, match, clips)
    budget.check(budget.arcs, budget.states)

    # Evaluation is the first operation that reads the score/point/serve references.
    root = (PROJECT_ROOT / "data").resolve()
    resolver = PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=root,
            artifact_root=PROJECT_ROOT,
            checkpoint_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )
    references = read_meiji_references(dataset, observed, resolver=resolver)
    if {key: references.audit[key] for key in REFERENCE_PINS} != reference_pins:
        raise ValueError("Scoring references differ from the pinned C18 references")
    report = {
        "condition": asdict(condition),
        "scope": "final" if final else "development",
        "source_head": source_commit(),
        "input_sha256": observed.pins,
        **({"reference_audit": references.audit} if final else {}),
        "baseline": evaluate_prediction(match, baseline, references, splits=splits),
        **{
            method: evaluate_joint(
                graph,
                layers,
                unfiltered,
                match,
                references,
                splits=splits,
                include_fact_status=True,
            )
            for method, layers in (
                ("forward", forward),
                ("connected", support.connected),
            )
        },
        "weighted": [
            {
                "player_weight": player,
                "repair_weight": repair,
                "inference_seconds": seconds,
                **weighted_diagnostics(
                    graph,
                    support.connected,
                    paths,
                    references,
                    splits=splits or C18.SPLITS,
                ),
            }
            for player, repair, paths, seconds in outputs
        ],
        "graph": {
            "minimum_rejected_groups": support.rejected,
            "local_seconds": graph.local_seconds,
            "graph_seconds": graph.graph_seconds,
            "layers": len(graph.lattice.layers),
            "peak_arcs_at_layer": max(map(len, graph.lattice.layers)),
            "observed_support_arcs": sum(map(len, support.connected)),
            "rules_support_arcs": sum(map(len, unfiltered)),
        },
        "diagnostic_connections": joins,
    }
    budget.check(budget.arcs, budget.states)
    report["execution"] = budget.receipt()
    if name == "wrists-auto":
        report["c18_stable_sha256"] = check_control(report, references.audit, final)
    if condition.relaxed_constraint is not None:
        report["diagnostic_only"] = True
        report["graph"]["unfiltered_diagnostic_arcs"] = report["graph"].pop(
            "rules_support_arcs"
        )
        for method in (report["forward"], report["connected"]):
            for row in method["rows"]:
                row["unfiltered_diagnostic_candidates"] = row.pop(
                    "rule_only_score_after_candidates"
                )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=CONDITIONS)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("players", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--started", type=float, required=True)
    args = parser.parse_args()
    budget = Budget(args.started)
    remaining = CONDITION_SECONDS - (monotonic() - args.started)
    if remaining <= 0:
        budget.interrupt()
    signal.signal(signal.SIGALRM, budget.interrupt)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        selection = json.loads(args.selection.read_text()) if args.selection else None
        report = measure(
            args.dataset,
            args.players,
            json.loads((args.players / "pins.json").read_text()),
            args.condition,
            budget,
            final=selection is not None,
            frozen_inputs=selection["conditions"][args.condition]["input_sha256"]
            if selection
            else None,
            reference_pins=selection["reference_pins"] if selection else REFERENCE_PINS,
        )
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    except (ValueError, RuntimeError):
        print(
            json.dumps({"condition": args.condition, "execution": budget.receipt()}),
            file=sys.stderr,
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
