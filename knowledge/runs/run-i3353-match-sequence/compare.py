"""Run one pinned C18 condition over the full observation timeline."""

from __future__ import annotations

import argparse
import json
import resource
import signal
import subprocess
import sys
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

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
    read_meiji_observations,
    read_meiji_references,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    load_player_evidence,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT

PLAN_COMMIT = "c1752ec4ba17d06ea3b7152560afab5bf7e2690b"
PINS = {
    "match_default": "1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4",
    "gt_id": "f624c730f559099b712fc5a06e25df08b5bf3834f4a2ba44a57d927b771f102c",
}
DEVELOPMENT = frozenset(("train", "val"))
SPLITS = DEVELOPMENT | {"test"}
GRID = tuple(product((0.5, 1.0, 2.0), (1.0, 2.0)))
SELECTION = "selection-after-review.json"


class ConditionBudget:
    def __init__(self) -> None:
        self.started = perf_counter()
        self.cpu_started = process_time()
        self.arcs = self.states = 0

    def receipt(self) -> dict:
        return {
            "wall_seconds": perf_counter() - self.started,
            "cpu_seconds": process_time() - self.cpu_started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "arcs": self.arcs,
            "states": self.states,
        }

    def check(self, arcs: int, states: int) -> None:
        self.arcs, self.states = arcs, states
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 2 * 1024**2:
            self.interrupt()

    def interrupt(self, *_args: object) -> None:
        raise RuntimeError(f"Condition budget exceeded: {self.receipt()}")


def _new_winners(baseline: dict, trial: dict, split: str) -> set[str]:
    held = {
        row["clip_id"]
        for row in baseline["rows"]
        if row["split"] == split and row["winner_side_held"]
    }
    return {
        row["clip_id"]
        for row in trial["rows"]
        if row["split"] == split
        and row["winner_side_correct"]
        and row["clip_id"] in held
    }


def _safety(base: dict, method: dict) -> list[str]:
    failures = []
    for section in ("facts", "serve_attempts"):
        for name, current in method[section].items():
            old = base[section].get(name)
            if old is None:
                continue
            old_rate = old["false_confirmation_rate"] or 0
            new_rate = current["false_confirmation_rate"] or 0
            if current["wrong"] > old["wrong"] or new_rate > old_rate:
                failures.append(f"{section}.{name}")
    return failures


def _criteria(baseline: dict, forward: dict, connected: dict, split: str) -> dict:
    base, current = (report["groups"][split] for report in (baseline, connected))
    newly_correct = _new_winners(baseline, connected, split)
    from_backward = sorted(newly_correct - _new_winners(baseline, forward, split))
    gains = {
        key: current["facts"][key]["included"] - base["facts"][key]["included"]
        for key in ("score_after", "scored_transition")
    }
    boundary_losses = [
        f"{metric}.{kind}"
        for metric in ("point_detection", "game_boundaries", "serve_detections")
        for kind in ("precision", "recall")
        if (current[metric][kind] or 0) < (base[metric][kind] or 0)
    ]
    safety = _safety(base, current)
    ratio = current["median_score_after_candidate_ratio"]
    advanced = any(
        row["clip_id"] > "video_000/clip_011" and row["connected_score_edges"]
        for row in connected["rows"]
    )
    if split == "val":
        passes = (
            not safety
            and len(newly_correct) >= 2
            and min(gains.values()) >= 2
            and bool(from_backward)
            and ratio is not None
            and ratio < 1
            and not boundary_losses
            and advanced
        )
    else:
        passes = not safety and bool(newly_correct) and gains["score_after"] >= 1
    return {
        "passes": passes,
        "safety_failures": safety,
        "new_correct_winner_ends": sorted(newly_correct),
        "winner_ends_resolved_with_backward": from_backward,
        "inclusion_gains": gains,
        "candidate_ratio": ratio,
        "boundary_losses": boundary_losses,
        "advances_after_clip_011": advanced,
    }


def _selection() -> dict:
    relative = Path(__file__).resolve().relative_to(PROJECT_ROOT).parent / SELECTION
    try:
        frozen = subprocess.check_output(
            ["git", "show", f"HEAD:{relative.as_posix()}"],
            cwd=PROJECT_ROOT,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Commit {SELECTION} before scoring the test split") from error
    selected = json.loads(frozen)
    inference_tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD:src/tennis_scene/analytics/point_outcome/sequence"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()
    if (
        selected["plan_commit"] != PLAN_COMMIT
        or selected["inference_tree"] != inference_tree
        or (selected["player_weight"], selected["repair_weight"]) not in GRID
    ):
        raise ValueError("The frozen selection disagrees with the preregistration")
    return selected


def run(args: argparse.Namespace, budget: ConditionBudget) -> dict:
    selected = _selection() if args.scope == "final" else None
    splits = None if selected else DEVELOPMENT
    root = (PROJECT_ROOT / "data").resolve()
    meiji = root / "tennis_multiview" / "processed" / "meiji_4cam"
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
    observed = read_meiji_observations(
        meiji,
        boundaries=args.boundaries,
        opening=args.opening,
        identity=args.identity,
    )
    release = observed.release
    match = observed.match
    evidence = load_player_evidence(
        args.players,
        PINS[args.identity],
        match,
        dataset=release.dataset_id,
        video=release.video_id,
        manifest=release.manifest_sha256,
        sums=release.sha256sums_sha256,
        condition=args.identity,
    )
    baseline_prediction = infer_baseline(match)
    graph = build_graph(
        match, evidence, terminal_mode="unconstrained",
        sequence_rules="legacy", check_budget=budget.check,
    )
    support = reachability(graph.lattice)
    forward = support.through_windows(graph.window_layers)
    rules = reachability(graph.lattice, rules_only=True).connected
    grid = (
        ((selected["player_weight"], selected["repair_weight"]),) if selected else GRID
    )
    weighted_predictions = []
    for players, repairs in grid:
        start = perf_counter()
        paths = weighted_paths(graph.lattice, support, players=players, repairs=repairs)
        weighted_predictions.append((players, repairs, paths, perf_counter() - start))
    # At this point inference has never opened the score or outcome reference.
    references = read_meiji_references(meiji, observed, resolver=resolver)
    baseline = evaluate_prediction(
        match, baseline_prediction, references, splits=splits
    )
    methods = {
        key: evaluate_joint(graph, layers, rules, match, references, splits=splits)
        for key, layers in (
            ("forward_dp", forward),
            ("connected_dp", support.connected),
        )
    }
    weighted = [
        {
            "player_weight": players,
            "repair_weight": repairs,
            "inference_seconds": seconds,
            **weighted_diagnostics(
                graph, support.connected, paths, references, splits=splits or SPLITS
            ),
        }
        for players, repairs, paths, seconds in weighted_predictions
    ]
    return {
        "schema": "meiji_joint_sequence_comparison.v1",
        "source_head": source_commit(),
        "plan_commit": PLAN_COMMIT,
        "condition": {
            "boundaries": args.boundaries,
            "opening": args.opening,
            "identity": args.identity,
            "events": match.condition,
            "rules": match.setup.rules.profile.version,
        },
        "scope": args.scope,
        "input_sha256": {**observed.pins, "c16": PINS[args.identity]},
        **({"reference_audit": references.audit} if selected else {}),
        "baseline": baseline,
        **methods,
        "weighted": weighted,
        "adoption": {
            key: _criteria(
                baseline, methods["forward_dp"], methods["connected_dp"], key
            )
            for key in (("val", "test") if selected else ("val",))
        },
        "graph": {
            "minimum_rejected_groups": support.rejected,
            "local_seconds": graph.local_seconds,
            "graph_seconds": graph.graph_seconds,
            "layers": len(graph.lattice.layers),
            "peak_arcs_at_layer": max(map(len, graph.lattice.layers)),
            "observed_support_arcs": sum(map(len, support.connected)),
            "rules_support_arcs": sum(map(len, rules)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=("development", "final"))
    parser.add_argument(
        "--boundaries", required=True, choices=("observed", "oracle_clip")
    )
    parser.add_argument("--opening", required=True, choices=("unknown", "c2"))
    parser.add_argument("--identity", required=True, choices=tuple(PINS))
    parser.add_argument("--players", required=True, type=Path)
    args = parser.parse_args()
    budget = ConditionBudget()
    signal.signal(signal.SIGALRM, budget.interrupt)
    signal.alarm(120)
    try:
        report = run(args, budget)
        budget.check(budget.arcs, budget.states)
        report["execution"] = budget.receipt()
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (RuntimeError, ValueError):
        print(json.dumps({"budget": budget.receipt()}), file=sys.stderr)
        raise
    finally:
        signal.alarm(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
