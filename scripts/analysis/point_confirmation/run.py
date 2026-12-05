"""Reproduce E001 on the pinned V6 match and publish train-only diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections import Counter
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, cast

from src.tennis_scene.analytics.point_outcome.sequence.confirmation.__main__ import (
    _resolver,
)
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    summarize,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluate_confirmation import (
    PLAYER_PINS,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import References
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    MeijiObservations,
    read_meiji_observations,
    read_meiji_references,
)
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import (
    CONDITIONS,
    CONTROL,
    DEGRADED,
    Condition,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.inference_benchmark_inputs import read_pinned_json

from .baseline import REFERENCE_SHA, ignore_resources, run_entry, write_json
from .diagnose import condition_report, inventory, losses
from .local_evidence import ITEMS
from .replay import Reference

Row = dict[str, Any]


def replay_references(refs: References, path: Path) -> tuple[Reference, ...]:
    records = {row["clip_id"]: row for row in json.loads(path.read_bytes())["points"]}
    result = []
    for ref in refs.points:
        row = records[ref.clip_id]
        serves = tuple(
            (
                serve["source_event_id"],
                serve["serve_number"],
                serve["replay_index"],
                serve["result"] if serve["result"] != "unknown" else None,
            )
            for serve in row["serve_attempts"]
        )
        result.append(
            Reference(
                ref,
                {
                    "terminal_cause": ref.terminal_cause,
                    "deciding_shot": row["deciding_contact_event_id"],
                    "serve_attempts": serves
                    if serves and all(None not in serve for serve in serves)
                    else None,
                    "point_start": ref.start_frame,
                },
            )
        )
    return tuple(result)


def _worker(
    conn: Connection,
    root: Path,
    original: MeijiObservations,
    fixed: Row,
    reference: References,
    refs: Sequence[Reference],
    case: Condition,
    mode: TerminalMode,
) -> None:
    with (
        conn,
        open(os.devnull, "w") as sink,
        redirect_stderr(sink),
        redirect_stdout(sink),
    ):
        try:
            result = condition_report(
                root, original, fixed, reference, refs, case, mode
            )
        except Exception as error:
            locations = [
                f"{Path(frame.filename).name}:{frame.lineno}"
                for frame in traceback.extract_tb(error.__traceback__)[-4:]
            ]
            conn.send((None, f"{type(error).__name__} at {' '.join(locations)}"))
        else:
            conn.send((result, None))


def measure_separately(
    root: Path,
    original: MeijiObservations,
    fixed: Row,
    reference: References,
    refs: Sequence[Reference],
    case: Condition,
    mode: TerminalMode,
) -> Row:
    # Fresh child for each condition and mode. The whole match stays in memory.
    context = get_context("fork")
    received, sent = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker,
        args=(sent, root, original, fixed, reference, refs, case, mode),
    )
    process.start()
    sent.close()
    with received:
        try:
            report, error = received.recv()
        except EOFError:
            report, error = None, "condition closed its result channel"
    process.join()
    code = process.exitcode
    process.close()
    if error is not None or code != 0:
        raise RuntimeError(f"{mode}/{case.label} failed ({code}): {error}")
    return cast(Row, report)


def _upper_cell(control: Row, mask: str, item: str, distance: str) -> str:
    result = control["upper"][mask]["search"].get(distance)
    if result is None:
        return "—"
    value = result["items"][item]["U"]
    return str(value) if value is not None else "経路なし"


def _difference(first: str, second: str) -> str:
    if first.isdecimal() and second.isdecimal():
        return str(int(first) - int(second))
    return "—"


def tables(modes: Row) -> str:
    lines = [
        "# E001 train の診断結果",
        "",
        "上限の比較は k=3。複数の合法世界で値が変わった点を除いた件数を U とする。",
        "経路なしは、探索範囲内でマスクと規則を同時に満たす世界が得られなかった場合。",
        "",
        "## 表1　DP とマスクの上限",
        "",
        "| モード | 項目 | D | U_cur | U_design | U_cur − D | U_design − D |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, conditions in modes.items():
        control = conditions[CONTROL.label]
        for item in ITEMS:
            dp = str(control["upper"]["current"]["search"]["3"]["items"][item]["D"])
            current = _upper_cell(control, "current", item, "3")
            design = _upper_cell(control, "design", item, "3")
            lines.append(
                f"| {mode} | {item} | {dp} | {current} | {design} | "
                f"{_difference(current, dp)} | {_difference(design, dp)} |"
            )
    lines.extend(
        (
            "",
            "## 表2　関門別の寄与とサーブ観測の除外",
            "",
            "| モード | 項目 | 欠測関門のみ ΔU | 時刻窓のみ ΔU | サーブ面なし U | サーブ端なし U | サーブ面・端なし U |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for mode, conditions in modes.items():
        control = conditions[CONTROL.label]
        for item in ITEMS:
            current = _upper_cell(control, "current", item, "3")
            gap = _difference(_upper_cell(control, "gap_only", item, "3"), current)
            time = _difference(_upper_cell(control, "time_only", item, "3"), current)
            ablations = " | ".join(
                _upper_cell(control, mask, item, "3")
                for mask in (
                    "without_service_court",
                    "without_serve_end",
                    "without_service_court_or_serve_end",
                )
            )
            lines.append(f"| {mode} | {item} | {gap} | {time} | {ablations} |")
    lines.extend(("", "## 表3　対照での確定を失った段階", ""))
    for mode, conditions in modes.items():
        lines.extend(
            (
                f"### {mode}",
                "",
                "各セルは seed 42・43・44 の順。局所保留理由の内訳は次の表に掲載。",
                "",
                "| 劣化 | 項目 | 局所保留 | DP 波及 | 局所・DP 保持 | DP のみ保持 | 対照から局所保留 | 値の変化 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            )
        )
        columns = (
            "local_hold",
            "dp_propagation",
            "both_retained",
            "dp_retained_only",
            "already_local_hold",
            "value_changed",
        )
        for axis, level in dict.fromkeys(
            (case.axis, case.strength) for case in DEGRADED
        ):
            trials = [
                conditions[case.label]["losses"]
                for case in DEGRADED
                if (case.axis == axis and case.strength == level)
            ]
            for item in ITEMS:
                counts = " | ".join(
                    " / ".join(
                        str(trial[item]["stages"].get(stage, 0)) for trial in trials
                    )
                    for stage in columns
                )
                lines.append(f"| {axis} {level:g} | {item} | {counts} |")
        lines.append("")
    lines.extend(
        (
            "## 局所保留理由の内訳",
            "",
            "| モード | 条件 | 項目 | 理由と件数 |",
            "| --- | --- | --- | --- |",
        )
    )
    for mode, conditions in modes.items():
        for case, group in conditions.items():
            for name, row in group["inventory"].items():
                reasons = ", ".join(
                    f"`{key}` {count}" for key, count in row["reasons"].items()
                )
                lines.append(f"| {mode} | {case} | {name} | {reasons or 'なし'} |")
    lines.extend(
        (
            "",
            "## 保留の分類と感度",
            "",
            "各セルは作り／情報の順。条件と項目ごとの内訳は診断 JSON にも収録。",
            "",
            "| モード | 条件 | 項目 | 8・±3 | 4・±3 | 16・±3 | 8・±2 | 8・±5 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for mode, conditions in modes.items():
        for case, group in conditions.items():
            for name, row in group["inventory"].items():
                classes = [
                    row["classes"][key]
                    for key in ("design", "gap_4", "gap_16", "time_2", "time_5")
                ]
                counts = " | ".join(
                    f"{entry.get('design', 0)} / {entry.get('information', 0)}"
                    for entry in classes
                )
                lines.append(f"| {mode} | {case} | {name} | {counts} |")
    lines.extend(
        (
            "",
            "## 測定が支持した置き換えと参照の不一致",
            "",
            "| モード | 条件 | 点 | 関門 | 項目 | 置き換え | 参照 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        )
    )
    for mode, conditions in modes.items():
        for case, condition in conditions.items():
            for clip, row in condition["rows"].items():
                for variant, policy in row["sensitivities"].items():
                    for item, entry in policy["reference_mismatches"].items():
                        lines.append(
                            f"| {mode} | {case} | {clip} | {variant} | {item} | "
                            f"`{entry['replacement']}` | `{entry['reference']}` |"
                        )
    lines.extend(
        (
            "",
            "## B5 の保留に関わったフレーム",
            "",
            "単独削除、単独復元、または実行中に記録した打球から着地までの関門のいずれかで関連が見つかったフレーム。",
            "",
            "| モード | 条件 | 打球から着地 | 点の途中 | 点の外 | 境界不明 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        )
    )
    for mode, conditions in modes.items():
        for case, condition in conditions.items():
            if not case.startswith("B5"):
                continue
            zones = Counter(
                row["zone"]
                for trial in condition["rows"].values()
                for row in trial["dropped_frames"]
                if row["single_drop_hold"]
                or row["single_restore_recovered"]
                or row["blocked_flight_gate"]
            )
            lines.append(
                f"| {mode} | {case} | {zones['deciding_shot_to_landing']} | "
                f"{zones['rally']} | {zones['outside_point']} | {zones['point_boundary_unobserved']} |"
            )
    return "\n".join(lines) + "\n"


def complete_report(output: Path, modes: Row, head: str) -> None:
    baseline_path = output / "baseline-train.json"
    baseline = json.loads(baseline_path.read_text())
    reevaluated = {**baseline, "candidate": "E001", "commit": head, "modes": {}}
    for mode, conditions in modes.items():
        replayed = {}
        for case, condition in conditions.items():
            expected = baseline["modes"][mode]["conditions"][case]
            for pin in ("observation_sha256", "player_evidence_sha256"):
                if condition[pin] != expected[pin]:
                    raise ValueError(
                        f"Diagnostic input pin differs from evaluate for {mode}/{case}"
                    )
            if ignore_resources(condition["official"]) != ignore_resources(
                expected["splits"]["train"]
            ):
                raise ValueError(
                    f"Diagnostic DP scoring differs from evaluate for {mode}/{case}"
                )
            replayed[case] = {**expected, "splits": {"train": condition["official"]}}
        reevaluated["modes"][mode] = {
            "conditions": replayed,
            "splits": summarize(replayed, ("train",)),
        }
    trial_path = output / "diagnostic-dp-train.json"
    write_json(trial_path, reevaluated)
    comparison = run_entry(
        ["compare", "--baseline", str(baseline_path), "--candidate", str(trial_path)]
    )
    write_json(output / "compare-train.json", comparison)
    write_json(output / "diagnostics-train.json", {"commit": head, "modes": modes})
    (output / "E001-tables.md").write_text(tables(modes))
    names = (
        "baseline-train.json",
        "diagnostic-dp-train.json",
        "compare-train.json",
        "diagnostics-train.json",
        "E001-tables.md",
    )
    lines = [
        f"{sha256((output / name).read_bytes()).hexdigest()}  {name}" for name in names
    ]
    (output / "sha256.txt").write_text("\n".join(lines) + "\n")
    print("Train-only diagnostic and evaluator parity completed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--players", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--terminal-mode", choices=TERMINAL_MODES, action="append")
    parser.add_argument(
        "--case", choices=[case.label for case in CONDITIONS], action="append"
    )
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    head = source_commit()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    modes = args.terminal_mode or TERMINAL_MODES
    cases = [case for case in CONDITIONS if not args.case or case.label in args.case]
    if not args.collect:
        data_root = args.data_root.resolve()
        root = data_root / "tennis_multiview/processed/meiji_4cam"
        fixed = read_pinned_json(args.players, PLAYER_PINS["match_default"])
        original = read_meiji_observations(
            root, boundaries="observed", opening="unknown"
        )
        reference = read_meiji_references(
            root,
            original,
            resolver=_resolver(data_root),
            first_server_is_a=True,
            terminal_reference=(args.reference, REFERENCE_SHA),
        )
        refs = replay_references(reference, args.reference)
        for case in cases:
            for mode in modes:
                report = measure_separately(
                    root, original, fixed, reference, refs, case, mode
                )
                report["commit"] = head
                write_json(output / f"{mode}-{case.label}.json", report)
                print(f"Measured {mode}/{case.label}", flush=True)
        return

    all_modes = {}
    for mode in TERMINAL_MODES:
        conditions: Row = {}
        for case in CONDITIONS:
            report = json.loads((output / f"{mode}-{case.label}.json").read_text())
            if report.pop("commit") != head:
                raise ValueError(
                    "The condition artifacts must share the current experiment commit"
                )
            report["inventory"] = inventory(report["rows"])
            if case in DEGRADED:
                report["losses"] = losses(
                    conditions[case.control]["rows"], report["rows"]
                )
            conditions[case.label] = report
        all_modes[mode] = conditions
    complete_report(output, all_modes, head)


if __name__ == "__main__":
    try:
        # Input loaders may throw an error naming a held-out clip. Only the
        # exception type and source position are emitted from this boundary.
        main()
    except Exception as exc:
        frames = traceback.extract_tb(exc.__traceback__)[-4:]
        print(
            f"{type(exc).__name__}: "
            + " ".join(
                f"{Path(frame.filename).name}:{frame.lineno}" for frame in frames
            ),
            file=sys.stderr,
        )
        raise SystemExit(1) from None
