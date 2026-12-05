"""Run the fixed robustness grid with a fresh process per paired condition."""

from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

import numpy as np
from degradation import (
    Condition,
    DegradedInput,
    canonical_bytes,
    conditions,
    degrade,
    input_digest,
)
from summarize import decide, score_gaps

from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_baseline
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchPrediction
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    _source_prediction,
    evaluate_prediction,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    JointGraph,
    build_graph,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    Layers,
    _owns_point,
    evaluate_joint,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import reachability
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    MeijiObservations,
    read_meiji_observations,
    read_meiji_references,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    load_player_evidence,
)
from src.utils.configuration import PathResolver, RuntimePathRoots

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
REPO_RUN = RUN.relative_to(ROOT)
PLAN_COMMIT = "5213543fa66b8372b905094f5d81129471b3aea2"
DEVELOPMENT = frozenset({"train", "val"})
CODE_FILES = ("degradation.py", "run.py", "summarize.py", "parity.json")
METHODS = ("baseline", "connected_dp")


def _git(*args: str) -> bytes:
    return subprocess.check_output(("git", *args), cwd=ROOT).strip()


def _require_preregistration() -> dict[str, Any]:
    subprocess.run(
        ("git", "merge-base", "--is-ancestor", PLAN_COMMIT, "HEAD"),
        cwd=ROOT,
        check=True,
    )
    for name in ("plan.md", "conditions.json"):
        if (RUN / name).read_bytes() != subprocess.check_output(
            ("git", "show", f"{PLAN_COMMIT}:{REPO_RUN / name}"), cwd=ROOT
        ):
            raise ValueError(f"Changed preregistration: {name}")
    return json.loads((RUN / "conditions.json").read_bytes())


def _code() -> dict[str, Any]:
    code_paths = ["src", *(str(REPO_RUN / name) for name in CODE_FILES)]
    if _git("status", "--porcelain", "--", *code_paths):
        raise ValueError(
            "Commit the inference and scoring code before starting a batch"
        )
    return {
        "source_tree": _git("rev-parse", "HEAD:src").decode(),
        "run_files": {
            name: sha256((RUN / name).read_bytes()).hexdigest() for name in CODE_FILES
        },
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


class ConditionBudget:
    def __init__(self, limits: dict[str, int]) -> None:
        self.limits = limits
        self.start = perf_counter()
        self.start_cpu = process_time()
        self.arcs = self.states = 0
        self.phase = "input"

    def receipt(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "wall_seconds": perf_counter() - self.start,
            "cpu_seconds": process_time() - self.start_cpu,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "arcs": self.arcs,
            "states": self.states,
        }

    def check(self, arcs: int, states: int) -> None:
        self.arcs, self.states = arcs, states
        measured = self.receipt()
        if (
            measured["peak_rss_kib"] >= 0.95 * self.limits["condition_rss_mib"] * 1024
            or measured["wall_seconds"] >= 0.95 * self.limits["condition_wall_seconds"]
        ):
            self.interrupt()

    def interrupt(self, *_args: object) -> None:
        raise RuntimeError(
            f"Condition approached the preregistered limit: {self.receipt()}"
        )


@dataclass(frozen=True, slots=True)
class Inference:
    inputs: DegradedInput
    digest: str
    baseline: MatchPrediction
    graph: JointGraph
    support: Layers
    rules: Layers
    minimum_rejected: int


def predict(
    plan: dict[str, Any],
    condition: Condition,
    loaded: MeijiObservations,
    players: Path,
    budget: ConditionBudget,
    expected_input: str | None = None,
) -> Inference:
    release = loaded.release
    pins = plan["input_sha256"]
    if any(
        loaded.pins.get(name) != value for name, value in pins.items() if name != "c16"
    ):
        raise ValueError("V6 inputs differ from the preregistration")
    evidence = load_player_evidence(
        players,
        pins["c16"],
        loaded.match,
        dataset=release.dataset_id,
        video=release.video_id,
        manifest=release.manifest_sha256,
        sums=release.sha256sums_sha256,
        condition="match_default",
    )
    budget.phase = "degradation"
    inputs = degrade(condition, plan, loaded.match, evidence)
    digest = input_digest(inputs)
    if expected_input is not None and digest != expected_input:
        raise ValueError("Degraded input differs from the frozen development receipt")
    budget.phase = "inference"
    baseline = infer_baseline(inputs.match)
    graph = build_graph(
        inputs.match, inputs.players, terminal_mode="unconstrained",
        sequence_rules="legacy", check_budget=budget.check,
    )
    support = reachability(graph.lattice)
    rules = reachability(graph.lattice, rules_only=True).connected
    budget.check(budget.arcs, budget.states)
    if input_digest(inputs) != digest:
        raise ValueError("An estimator mutated the common input")
    return Inference(
        inputs, digest, baseline, graph, support.connected, rules, support.rejected
    )


def _progress_rows(
    inferred: Inference, splits: dict[str, str]
) -> dict[str, list[dict[str, Any]]]:
    match, graph = inferred.inputs.match, inferred.graph
    windows = inferred.inputs.source_windows
    order = (
        tuple((entry.clip_id, entry.window, entry) for entry in windows)
        if windows is not None
        else tuple((clip.clip_id, i, None) for i, clip in enumerate(match.clips))
    )
    baseline, joint = [], []
    for clip_id, index, source in order:
        clip = match.clips[index]
        b = inferred.baseline.clips[index]
        if source is None:
            serves = tuple(serve for point in b.points for serve in point.serves)
        else:
            b, serves = _source_prediction(clip, b, source)
        baseline.append(
            {
                "clip_id": clip_id,
                "split": splits[clip_id],
                "observed_edges": sum(
                    len(step.transitions)
                    for point, step in zip(
                        b.points, b.steps[: len(b.points)], strict=True
                    )
                    if point.serves
                ),
                "reasons": sorted(
                    {step.hold_reason for step in b.steps if step.hold_reason}
                    | {
                        point.outcome.hold_reason
                        for point in b.points
                        if point.outcome.hold_reason
                    }
                ),
                "serve_events": sorted(
                    {serve.attempt.source_event_id for serve in serves}
                ),
                "terminal_events": sorted(
                    {
                        key
                        for point in b.points
                        for key in (
                            *point.outcome.evidence_event_ids,
                            point.outcome.terminal_event_id,
                        )
                        if key is not None
                    }
                ),
            }
        )

        first, stop = graph.window_layers[index]
        arcs = [
            arc
            for row in inferred.support[first:stop]
            for arc in row
            if source is None
            or (
                (choice := graph.choices[arc.choice]).start_frame < source.stop
                and source.start < choice.stop_frame
            )
        ]
        points = [
            graph.choices[arc.choice]
            for arc in arcs
            if _owns_point(graph, arc, source)
            and graph.choices[arc.choice].point is not None
        ]
        joint.append(
            {
                "clip_id": clip_id,
                "split": splits[clip_id],
                "observed_edges": sum(
                    not choice.latent and bool(choice.point and choice.point.serves)
                    for choice in points
                ),
                "latent_edges": sum(choice.latent for choice in points),
                "skip_edges": sum(
                    graph.choices[arc.choice].point is None for arc in arcs
                ),
                "rejecting_edges": sum(bool(arc.cost.rejected) for arc in arcs),
                "reasons": sorted(
                    {
                        reason
                        for arc in arcs
                        if (reason := graph.choices[arc.choice].reason) is not None
                    }
                ),
                "serve_events": sorted(
                    {
                        serve.attempt.source_event_id
                        for arc in arcs
                        if (point := graph.choices[arc.choice].point) is not None
                        for serve in point.serves
                        if source is None or source.contains(serve.frame)
                    }
                ),
                "terminal_events": sorted(
                    {
                        key
                        for choice in points
                        if choice.point is not None
                        for key in (
                            *choice.point.outcome.evidence_event_ids,
                            choice.point.outcome.terminal_event_id,
                        )
                        if key is not None
                    }
                ),
            }
        )
    return {"baseline": baseline, "connected_dp": joint}


def control_hashes(report: dict[str, Any]) -> dict[str, str]:
    base = report["baseline"]
    normalized = {
        **{
            name: value
            for name, value in base.items()
            if name not in ("timing", "groups")
        },
        "groups": {
            split: {
                name: value for name, value in group.items() if name != "local_seconds"
            }
            for split, group in base["groups"].items()
        },
    }
    return {
        "baseline": sha256(canonical_bytes(normalized)).hexdigest(),
        "connected_dp": sha256(canonical_bytes(report["connected_dp"])).hexdigest(),
    }


def verify_control(
    report: dict[str, Any], scope: str, parity: dict[str, Any]
) -> dict[str, str]:
    actual = control_hashes(report)
    if actual != parity["methods"][scope]:
        raise ValueError(f"Unperturbed outputs differ from C18: {actual}")
    return actual


def _resolver(root: Path) -> PathResolver:
    return PathResolver(
        RuntimePathRoots(
            project_root=ROOT,
            data_root=root,
            artifact_root=ROOT,
            checkpoint_root=ROOT,
            output_root=ROOT,
            cache_root=ROOT,
            external_asset_root=ROOT,
        )
    )


def run_condition(
    plan: dict[str, Any],
    condition: Condition,
    budget: ConditionBudget,
    data: Path,
    players: Path,
    scope: str,
    expected_input: str | None = None,
) -> dict[str, Any]:
    meiji = data / "tennis_multiview" / "processed" / "meiji_4cam"
    loaded = read_meiji_observations(meiji, boundaries="observed", opening="unknown")
    inferred = predict(plan, condition, loaded, players, budget, expected_input)
    allowed = DEVELOPMENT if scope == "development" else None
    splits = {clip.clip_id: clip.split for clip in loaded.release.clips}
    progress = _progress_rows(inferred, splits)
    include_attempt_errors = condition.axis != "clean"
    budget.phase = "scoring"
    refs = read_meiji_references(meiji, loaded, resolver=_resolver(data))
    match = inferred.inputs.match
    output = {
        "schema_version": 1,
        "condition": asdict(condition),
        "input_sha256": {**loaded.pins, "c16": plan["input_sha256"]["c16"]},
        "degraded_input_sha256": inferred.digest,
        "eligible": inferred.inputs.eligible,
        "edits": [
            {
                **asdict(edit),
                "clip_id": (clip := loaded.match.clips[edit.clip]).clip_id,
                "split": splits[clip.clip_id],
                "source_start_seconds": clip.source_start_s
                + edit.start / clip.track.fps,
                "source_stop_seconds": clip.source_start_s + edit.stop / clip.track.fps,
                **(
                    {
                        "next_clip": (
                            right := loaded.match.clips[edit.clip + 1]
                        ).clip_id,
                        "next_split": splits[right.clip_id],
                        "unobserved_seconds": right.source_start_s - clip.source_end_s,
                    }
                    if condition.axis in ("merged_boundary", "merge_gap_control")
                    else {}
                ),
            }
            for edit in inferred.inputs.edits
        ],
        "source_windows": [
            asdict(window) for window in inferred.inputs.source_windows or ()
        ],
        "minimum_rejected_groups": inferred.minimum_rejected,
        "baseline": evaluate_prediction(
            match,
            inferred.baseline,
            refs,
            splits=allowed,
            source_windows=inferred.inputs.source_windows,
            include_attempt_errors=include_attempt_errors,
        ),
        "connected_dp": evaluate_joint(
            inferred.graph,
            inferred.support,
            inferred.rules,
            match,
            refs,
            splits=allowed,
            source_windows=inferred.inputs.source_windows,
            include_attempt_errors=include_attempt_errors,
        ),
        "progress": {
            method: {
                "clips": [
                    row for row in rows if allowed is None or row["split"] in allowed
                ],
                "gaps": [
                    item
                    for item in score_gaps(rows)
                    if allowed is None or item["split"] in allowed
                ],
            }
            for method, rows in progress.items()
        },
    }
    if condition.axis == "clean":
        output["control_parity"] = verify_control(
            output, scope, json.loads((RUN / "parity.json").read_bytes())
        )
    budget.check(budget.arcs, budget.states)
    output["execution"] = budget.receipt()
    return output


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def freeze(development: Path) -> None:
    plan = _require_preregistration()
    raw = (development / "batch.json").read_bytes()
    receipt = json.loads(raw)
    if (
        receipt["scope"] != "development"
        or set(receipt["cases"]) != {condition.name for condition in conditions(plan)}
        or receipt["code"] != _code()
    ):
        raise ValueError(
            "Only a complete development batch at the current code can be frozen"
        )
    for name, case in receipt["cases"].items():
        if (
            sha256((development / f"{name}.json").read_bytes()).hexdigest()
            != case["report_sha256"]
        ):
            raise ValueError(f"Changed development result: {name}")
    _write(
        RUN / "selection.json",
        {
            "preregistration": PLAN_COMMIT,
            "development_receipt_sha256": sha256(raw).hexdigest(),
            "code": receipt["code"],
            "pins": receipt["pins"],
            "digests": {
                name: case["input_sha256"] for name, case in receipt["cases"].items()
            },
            "development_execution": receipt["execution"],
        },
    )


def _selection(code: dict[str, Any]) -> dict[str, Any]:
    selected = json.loads(_git("show", f"HEAD:{REPO_RUN / 'selection.json'}"))
    if selected["preregistration"] != PLAN_COMMIT or selected["code"] != code:
        raise ValueError(
            "Final scoring requires the committed development freeze and code"
        )
    return selected


def _child_cpu() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def run_batch(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    start, cpu_start = perf_counter(), process_time() + _child_cpu()
    code = _code()
    selected = _selection(code) if args.scope == "final" else None
    old = (
        selected["development_execution"]
        if selected is not None
        else {"wall_seconds": 0, "cpu_seconds": 0}
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    limits = plan["limits"]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONHASHSEED": "0",
    }
    cases = {}
    clean = None
    print(
        f"{args.scope}: {len(conditions(plan))} conditions at {_git('rev-parse', 'HEAD').decode()}",
        flush=True,
    )
    for condition in conditions(plan):
        wall = old["wall_seconds"] + perf_counter() - start
        cpu = old["cpu_seconds"] + process_time() + _child_cpu() - cpu_start
        if (
            wall + limits["condition_wall_seconds"] > limits["total_wall_seconds"]
            or cpu + limits["condition_wall_seconds"] > limits["total_cpu_seconds"]
        ):
            _write(
                out / "batch-limit.json",
                {
                    "next_condition": condition.name,
                    "wall_seconds": wall,
                    "cpu_seconds": cpu,
                    "completed": cases,
                },
            )
            raise RuntimeError(f"Batch approached its limit before {condition.name}")
        destination = out / f"{condition.name}.json"
        command = [
            sys.executable,
            "-B",
            str(RUN / "run.py"),
            "case",
            condition.name,
            "--scope",
            args.scope,
            "--players",
            str(args.players.resolve()),
            "--data",
            str(args.data.resolve()),
            "--output",
            str(destination),
        ]
        if selected is not None:
            command.extend(("--expected-input", selected["digests"][condition.name]))
        print(f"Starting {condition.name}", flush=True)
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            timeout=limits["condition_wall_seconds"],
            check=True,
        )
        report = json.loads(destination.read_bytes())
        if condition.axis == "clean":
            clean = report
        assert clean is not None
        if report["input_sha256"] != clean["input_sha256"] or (
            selected is not None and clean["input_sha256"] != selected["pins"]
        ):
            raise ValueError("Condition source pins differ within the batch")
        cases[condition.name] = {
            "input_sha256": report["degraded_input_sha256"],
            "report_sha256": sha256(destination.read_bytes()).hexdigest(),
            "execution": report["execution"],
            "decisions": {
                split: decide(report, clean, split, plan["minimum_retained_percent"])
                for split in report["connected_dp"]["groups"]
            },
        }
        print(
            json.dumps({"condition": condition.name, **report["execution"]}), flush=True
        )
    assert clean is not None
    _write(
        out / "batch.json",
        {
            "scope": args.scope,
            "source_head": _git("rev-parse", "HEAD").decode(),
            "preregistration": PLAN_COMMIT,
            "code": code,
            "pins": clean["input_sha256"],
            "cases": cases,
            "execution": {
                "wall_seconds": perf_counter() - start,
                "cpu_seconds": process_time() + _child_cpu() - cpu_start,
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("batch", "case"):
        sub = commands.add_parser(name)
        sub.add_argument("--scope", choices=("development", "final"), required=True)
        sub.add_argument("--players", type=Path, required=True)
        sub.add_argument("--data", type=Path, default=ROOT / "data")
        sub.add_argument("--output", type=Path, required=True)
        if name == "case":
            sub.add_argument("condition")
            sub.add_argument("--expected-input")
    commands.add_parser("freeze").add_argument("development", type=Path)
    args = parser.parse_args()
    plan = _require_preregistration()
    if args.command == "freeze":
        freeze(args.development)
    elif args.command == "batch":
        run_batch(args, plan)
    else:
        condition = {item.name: item for item in conditions(plan)}[args.condition]
        if (
            args.scope == "final"
            and args.expected_input != _selection(_code())["digests"][condition.name]
        ):
            raise ValueError("Final condition requires the committed input digest")
        budget = ConditionBudget(plan["limits"])
        signal.signal(signal.SIGALRM, budget.interrupt)
        signal.alarm(plan["limits"]["condition_wall_seconds"] - 5)
        try:
            _write(
                args.output,
                run_condition(
                    plan,
                    condition,
                    budget,
                    args.data.resolve(),
                    args.players,
                    args.scope,
                    args.expected_input,
                ),
            )
        except Exception:
            _write(args.output.with_suffix(".failure.json"), budget.receipt())
            print(
                json.dumps({"condition": condition.name, **budget.receipt()}),
                file=sys.stderr,
            )
            raise
        finally:
            signal.alarm(0)


if __name__ == "__main__":
    main()
