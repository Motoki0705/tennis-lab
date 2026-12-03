"""Check the C18 control and compare C20 predictions independently of scoring."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from run import (
    METHODS,
    ROOT,
    RUN,
    Condition,
    ConditionBudget,
    Inference,
    _code,
    _progress_rows,
    _require_preregistration,
    _resolver,
    _write,
    conditions,
    control_hashes,
    predict,
    score_gaps,
    verify_control,
)

from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    evaluate_prediction,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    evaluate_joint,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    MeijiObservations,
    read_meiji_observations,
    read_meiji_references,
)

REPLAY_SECONDS = 120
REPLAY_RSS_MIB = 3 * 1024
RSS_LIMIT_EXIT = 86
DIAGNOSTIC_CONDITION = "clip_missing_block-2-42"
PRE_REFERENCE_FIELDS = (
    "degraded_input_sha256",
    "minimum_rejected_groups",
    "source_windows",
    "progress",
)


class PredictionBudget(ConditionBudget):
    def __init__(self, output: Path, *, capped: bool) -> None:
        super().__init__({})
        self.output = output
        self.capped = capped

    def check(self, arcs: int, states: int) -> None:
        self.arcs, self.states = arcs, states
        if self.capped:
            execution = self.receipt()
            if execution["peak_rss_kib"] >= REPLAY_RSS_MIB * 1024:
                _write(self.output.with_suffix(".limit.json"), execution)
                raise SystemExit(RSS_LIMIT_EXIT)


class ReplayLimit(Exception):
    def __init__(self, details: dict[str, Any]) -> None:
        self.details = details
        super().__init__(str(details))


def _head() -> str:
    return subprocess.check_output(
        ("git", "rev-parse", "HEAD"), cwd=ROOT, text=True
    ).strip()


def _read_batch(raw_dir: Path) -> dict[str, Any]:
    raw = (raw_dir / "batch.json").read_bytes()
    if raw != (RUN / "receipts/final.json").read_bytes():
        raise ValueError("The completed fixed batch differs from the published receipt")
    return json.loads(raw)


def _saved_case(raw_dir: Path, name: str, receipt: dict[str, Any]) -> dict[str, Any]:
    raw = (raw_dir / f"{name}.json").read_bytes()
    if sha256(raw).hexdigest() != receipt["report_sha256"]:
        raise ValueError(f"Frozen case differs from the report hash: {name}")
    return json.loads(raw)


def _infer(
    condition: Condition,
    data: Path,
    players: Path,
    expected: str,
    budget: ConditionBudget | None = None,
) -> tuple[MeijiObservations, Inference, ConditionBudget]:
    plan = _require_preregistration()
    if budget is None:
        budget = ConditionBudget(plan["limits"])
    read = read_meiji_observations(
        data / "tennis_multiview/processed/meiji_4cam",
        boundaries="observed",
        opening="unknown",
    )
    return read, predict(plan, condition, read, players, budget, expected), budget


def _control_differences(
    saved: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    differences = {}
    for method in METHODS:
        before, after = saved[method], current[method]
        old_rows = {row["clip_id"]: row for row in before["rows"]}
        new_rows = {row["clip_id"]: row for row in after["rows"]}
        changes = {}
        for key in old_rows.keys() | new_rows.keys():
            old, new = old_rows.get(key, {}), new_rows.get(key, {})
            fields = {
                field: [old.get(field), new.get(field)]
                for field in old.keys() | new.keys()
                if old.get(field) != new.get(field)
            }
            if fields:
                changes[key] = fields
        differences[method] = {
            "clips": changes,
            "report_fields": sorted(
                field
                for field in before.keys() | after.keys()
                if field not in {"groups", "rows", "timing"}
                and before.get(field) != after.get(field)
            ),
            "group_fields": {
                split: sorted(
                    field
                    for field in before["groups"][split].keys() | group.keys()
                    if field != "local_seconds"
                    and before["groups"][split].get(field) != group.get(field)
                )
                for split, group in after["groups"].items()
                if split in before["groups"]
            },
        }
    return differences


def check_c18(args: argparse.Namespace) -> None:
    data = args.data.resolve()
    resolver = _resolver(data)
    receipt = _read_batch(args.frozen)["cases"]["clean"]
    read, inferred, budget = _infer(
        Condition("clean"), data, args.players, receipt["input_sha256"]
    )
    # This is the C18 clean regression. No degraded C20 output is scored here.
    budget.phase = "c18_control"
    references = read_meiji_references(
        data / "tennis_multiview/processed/meiji_4cam",
        read,
        resolver=resolver,
    )
    saved = _saved_case(args.frozen, "clean", receipt)
    parity = json.loads((RUN / "parity.json").read_bytes())
    expected = verify_control(saved, "final", parity)
    report = {
        "baseline": evaluate_prediction(
            inferred.inputs.match, inferred.baseline, references
        ),
        "connected_dp": evaluate_joint(
            inferred.graph,
            inferred.support,
            inferred.rules,
            inferred.inputs.match,
            references,
        ),
    }
    hashes = control_hashes(report)
    matched = hashes == expected
    evidence = {
        "source_head": _head(),
        "clips": len(read.match.clips),
        "matches": matched,
        "expected_sha256": expected,
        "actual_sha256": hashes,
        "execution": budget.receipt(),
    }
    if not matched:
        evidence["differences"] = _control_differences(saved, report)
    _write(args.output, evidence)
    if not matched:
        raise SystemExit(f"C18 control differs: {args.output}")


def _digest(value: Any) -> str:
    raw = json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":"), default=sorted
    ).encode()
    return sha256(raw).hexdigest()


def _prediction_digests(inferred: Inference) -> dict[str, dict[str, str]]:
    graph = inferred.graph
    baseline = {
        clip.clip_id: _digest(asdict(replace(clip, local_seconds=None)))
        for clip in inferred.baseline.clips
    }
    choice_digests: dict[int, str] = {}
    state_digests: dict[int, str] = {}
    # Preserve distinct path endpoints even when their projected match states agree.
    endpoint_ids: dict[int, int] = {}

    def endpoint(index: int) -> tuple[int, str]:
        if index not in state_digests:
            state_digests[index] = _digest(asdict(graph.states[index]))
        return endpoint_ids.setdefault(index, len(endpoint_ids)), state_digests[index]

    # The rules-only output used by C20 is the selectable score count at each
    # observation window. The span and opening preserve covering and ownership.
    counts = tuple(state.match.count for state in graph.states)
    spans = []
    for option in graph.choices:
        point = option.point
        opening = None if point is None or not point.serves else point.serves[0].frame
        spans.append(
            None
            if point is None
            else (
                option.start_frame,
                option.stop_frame,
                option.start_frame if opening is None else opening,
            )
        )
    connected, rules_only = {}, {}
    for clip, (first, stop) in zip(
        inferred.inputs.match.clips, graph.window_layers, strict=True
    ):
        layers = []
        for row in inferred.support[first:stop]:
            arcs = []
            for arc in row:
                if arc.choice not in choice_digests:
                    choice_digests[arc.choice] = _digest(
                        asdict(graph.choices[arc.choice])
                    )
                arcs.append(
                    (
                        endpoint(arc.before),
                        endpoint(arc.after),
                        arc.stop,
                        choice_digests[arc.choice],
                        asdict(arc.cost),
                    )
                )
            layers.append(arcs)
        connected[clip.clip_id] = _digest((first, stop, layers))
        rule_counts = defaultdict(set)
        for row in inferred.rules[first:stop]:
            for arc in row:
                span = spans[arc.choice]
                if span is not None:
                    rule_counts[span].add(counts[arc.after])
        projected = [
            (span, sorted(_digest(asdict(count)) for count in candidates))
            for span, candidates in sorted(rule_counts.items())
        ]
        rules_only[clip.clip_id] = _digest(projected)
    return {"baseline": baseline, "connected_dp": connected, "rules_only": rules_only}


def _emit_inference(args: argparse.Namespace) -> None:
    if args.uncapped and args.condition != DIAGNOSTIC_CONDITION:
        raise ValueError(f"Uncapped diagnostics require {DIAGNOSTIC_CONDITION}")
    plan = _require_preregistration()
    condition = {item.name: item for item in conditions(plan)}[args.condition]
    read, inferred, budget = _infer(
        condition,
        args.data.resolve(),
        args.players,
        args.expected_input,
        PredictionBudget(args.output, capped=not args.uncapped),
    )
    clips = _progress_rows(
        inferred, {item.clip_id: item.split for item in read.release.clips}
    )
    budget.phase = "prediction_digest"
    predictions = _prediction_digests(inferred)
    budget.check(budget.arcs, budget.states)
    _write(
        args.output,
        {
            "source_head": _head(),
            "degraded_input_sha256": inferred.digest,
            "minimum_rejected_groups": inferred.minimum_rejected,
            "source_windows": [
                asdict(window) for window in inferred.inputs.source_windows or ()
            ],
            "progress": {
                method: {"clips": rows, "gaps": score_gaps(rows)}
                for method, rows in clips.items()
            },
            "predictions": predictions,
            "execution": budget.receipt(),
        },
    )


def _prediction_process(
    checkout: Path,
    args: argparse.Namespace,
    name: str,
    expected: str,
    output: Path,
    version: str,
) -> dict[str, Any]:
    run_path = RUN.relative_to(ROOT)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (checkout, checkout / run_path, RUN))),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONHASHSEED": "0",
    }
    try:
        process = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "verify_predictions",
                "emit",
                name,
                "--data",
                str(args.data.resolve()),
                "--players",
                str(args.players.resolve()),
                "--output",
                str(output),
                "--expected-input",
                expected,
            ],
            cwd=checkout,
            env=env,
            timeout=REPLAY_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ReplayLimit(
            {
                "condition": name,
                "version": version,
                "wall_limit_seconds": REPLAY_SECONDS,
            }
        ) from None
    if process.returncode == RSS_LIMIT_EXIT:
        raise ReplayLimit(
            {
                "condition": name,
                "version": version,
                "rss_limit_mib": REPLAY_RSS_MIB,
                "execution": json.loads(output.with_suffix(".limit.json").read_bytes()),
            }
        )
    process.check_returncode()
    return json.loads(output.read_bytes())


def _output_digest(report: dict[str, Any]) -> str:
    return _digest(
        {field: report[field] for field in (*PRE_REFERENCE_FIELDS, "predictions")}
    )


def _previous_receipt(
    path: Path,
    expected: str,
    batch: dict[str, Any],
    batch_sha256: str,
) -> dict[str, Any]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("The previous comparison receipt does not match its hash")
    previous = json.loads(raw)
    reused = previous["cases"].keys() | previous["frozen_only"].keys()
    if (
        previous["frozen_head"] != batch["source_head"]
        or previous["frozen_batch_sha256"] != batch_sha256
        or previous["expected_conditions"] != len(batch["cases"])
        or previous["compared_conditions"] != len(previous["cases"])
        or reused - batch["cases"].keys()
        or any(not pair["matches"] for pair in previous["cases"].values())
    ):
        raise ValueError("The previous comparison does not match the frozen batch")
    paths = ["src", *(str(RUN.relative_to(ROOT) / f) for f in _code()["run_files"])]
    subprocess.run(
        (
            "git",
            "diff",
            "--exit-code",
            "--quiet",
            previous["repaired_head"],
            "HEAD",
            "--",
            *paths,
        ),
        cwd=ROOT,
        check=True,
    )
    return previous


def _load_replay(path: Path, digest: str) -> dict[str, Any]:
    replay = json.loads(path.read_bytes())
    if _output_digest(replay) != digest:
        raise ValueError(f"Reused prediction differs from the previous receipt: {path}")
    return replay


def _compare_pair(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    changed = {}
    for method, old in before["predictions"].items():
        new = after["predictions"][method]
        if old != new:
            changed[method] = sorted(
                clip
                for clip in old.keys() | new.keys()
                if old.get(clip) != new.get(clip)
            )
    return {
        "changed_clips": changed,
        "changed_fields": [
            field for field in PRE_REFERENCE_FIELDS if before[field] != after[field]
        ],
        "frozen_sha256": _output_digest(before),
        "repaired_sha256": _output_digest(after),
        "frozen_execution": before["execution"],
        "repaired_execution": after["execution"],
    }


def check_c20(args: argparse.Namespace) -> None:
    batch = _read_batch(args.frozen)
    trusted_head = batch["source_head"]
    frozen_root = args.frozen_checkout.resolve()
    for checkout in (frozen_root, ROOT):
        if subprocess.check_output(
            ("git", "status", "--porcelain"), cwd=checkout, text=True
        ).strip():
            raise ValueError(f"The prediction checkout must be clean: {checkout}")
    signature = batch["code"]
    frozen_rev = subprocess.check_output(
        ("git", "rev-parse", "HEAD", "HEAD:src"), cwd=frozen_root, text=True
    ).splitlines()
    frozen_run = frozen_root / RUN.relative_to(ROOT)
    repaired_code = _code()
    if (
        frozen_rev != [trusted_head, signature["source_tree"]]
        or any(
            sha256((frozen_run / filename).read_bytes()).hexdigest() != digest
            for filename, digest in signature["run_files"].items()
        )
        or any(repaired_code[key] != signature[key] for key in ("python", "numpy"))
    ):
        raise ValueError(
            "The frozen checkout or environment differs from the C20 receipt"
        )
    grid = conditions(_require_preregistration())
    if set(batch["cases"]) != {item.name for item in grid}:
        raise ValueError(
            "The frozen batch must contain the preregistered 85 conditions"
        )
    repaired_head = _head()
    batch_sha256 = sha256((args.frozen / "batch.json").read_bytes()).hexdigest()
    previous = (
        _previous_receipt(args.resume_from, args.resume_sha256, batch, batch_sha256)
        if args.resume_from is not None
        else {"cases": {}, "frozen_only": {}}
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cases = {}
    differences = []
    limit = None
    for item in grid:
        name = item.name
        receipt = batch["cases"][name]
        raw = _saved_case(args.frozen, name, receipt)
        expected_input = receipt["input_sha256"]
        print(f"Comparing {name}", flush=True)
        pair = previous["cases"].get(name)
        reused_frozen = pair or previous["frozen_only"].get(name)
        try:
            if reused_frozen is None:
                before = _prediction_process(
                    frozen_root,
                    args,
                    name,
                    expected_input,
                    out / f"{name}-frozen.json",
                    "frozen",
                )
            else:
                before = _load_replay(
                    args.resume_from.parent / f"{name}-frozen.json",
                    reused_frozen["frozen_sha256"],
                )
            if before["source_head"] != trusted_head or any(
                before[field] != raw[field] for field in PRE_REFERENCE_FIELDS
            ):
                raise ValueError(
                    f"The frozen replay differs from the saved outputs: {name}"
                )
            if pair is None:
                after = _prediction_process(
                    ROOT,
                    args,
                    name,
                    expected_input,
                    out / f"{name}-repaired.json",
                    "repaired",
                )
                expected_head = repaired_head
            else:
                after = _load_replay(
                    args.resume_from.parent / f"{name}-repaired.json",
                    pair["repaired_sha256"],
                )
                expected_head = previous["repaired_head"]
        except ReplayLimit as exc:
            limit = exc.details
            if limit["version"] == "repaired":
                limit["frozen_execution"] = before["execution"]
            break
        if after["source_head"] != expected_head:
            raise ValueError(
                f"The repaired replay has an unexpected source commit: {name}"
            )
        result = _compare_pair(before, after)
        result.update(
            reused_frozen=reused_frozen is not None, reused_repaired=pair is not None
        )
        cases[name] = result
        print(json.dumps({"condition": name, **result}, sort_keys=True), flush=True)
        if result["changed_clips"] or result["changed_fields"]:
            differences.append(name)
            break
    _write(
        out / "comparison.json",
        {
            "frozen_head": trusted_head,
            "repaired_head": repaired_head,
            "frozen_batch_sha256": batch_sha256,
            "previous_receipt_sha256": args.resume_sha256,
            "conditions": cases,
            "differences": differences,
            "limit": limit,
            "pending": sorted(batch["cases"].keys() - cases.keys()),
        },
    )
    if differences:
        raise SystemExit("C20 predictions differ: " + ", ".join(differences))
    if limit is not None:
        raise SystemExit(
            f"C20 prediction limit reached: {json.dumps(limit, sort_keys=True)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("c18-control", "c20-compare", "emit"):
        command = commands.add_parser(mode)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--players", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if mode == "emit":
            command.add_argument("condition")
            command.add_argument("--expected-input", required=True)
            command.add_argument("--uncapped", action="store_true")
        else:
            command.add_argument("--frozen", type=Path, required=True)
            if mode == "c20-compare":
                command.add_argument("--frozen-checkout", type=Path, required=True)
                command.add_argument("--resume-from", type=Path)
                command.add_argument("--resume-sha256")
    args = parser.parse_args()
    if args.mode == "c20-compare" and (
        (args.resume_from is None) != (args.resume_sha256 is None)
    ):
        parser.error("--resume-from and --resume-sha256 must be supplied together")
    {"c18-control": check_c18, "c20-compare": check_c20, "emit": _emit_inference}[
        args.mode
    ](args)


if __name__ == "__main__":
    main()
