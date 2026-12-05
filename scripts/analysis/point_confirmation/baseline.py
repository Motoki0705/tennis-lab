"""Run the pinned confirmation evaluator and preserve only train results."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.pipeline.provenance.source_identity import source_commit

BASE = "12d0555a8d5ba5331f6a9d0330149078a5346954"
REFERENCE_SHA = "897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654"
PUBLISHED_METRICS_SHA = (
    "db4600173dec4ed8d28859928812ffcc5dc0d4ac2bb4ca117ba3fe8d778ba3d1"
)
ENTRY = "src.tennis_scene.analytics.point_outcome.sequence.confirmation"
Row = dict[str, Any]


def write_json(path: Path, value: Row) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def train_view(report: Row, *, require_only_train: bool) -> Row:
    guard = {"train"}
    reference = report["terminal_cause_reference"]
    modes = {}
    if set(report["modes"]) != set(TERMINAL_MODES):
        raise ValueError("Both terminal modes are required")
    for mode, body in report["modes"].items():
        if require_only_train and body["splits"].keys() != guard:
            raise ValueError("Expected train-only evaluator output")
        conditions = {}
        for case, condition in body["conditions"].items():
            if require_only_train and condition["splits"].keys() not in (
                guard,
                {"train", "overall"},
            ):
                raise ValueError("Expected train-only condition report")
            data = {
                name: value
                for name, value in condition.items()
                if name not in ("opening", "splits", "M3_v1")
            }
            train = condition["splits"]["train"]
            data["splits"] = {"train": train}
            if "overall" in condition["splits"]:
                train_path = train["score_path_included"]
                if require_only_train and (
                    condition["splits"]["overall"]["score_path_included"] != train_path
                ):
                    raise ValueError("The requested path must match the train path")
                data["splits"]["overall"] = {"score_path_included": train_path}
            if "M3_v1" in condition:
                data["M3_v1"] = {"train": condition["M3_v1"]["train"]}
            conditions[case] = data
        modes[mode] = {
            "splits": {"train": body["splits"]["train"]},
            "conditions": conditions,
        }
    return {
        **report,
        "modes": modes,
        "terminal_cause_reference": {
            "sha256": reference["sha256"],
            "excluded": [
                row for row in reference["excluded"] if row["split"] == "train"
            ],
        },
    }


def ignore_resources(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: ignore_resources(item)
            for key, item in value.items()
            if key != "resources"
        }
    if isinstance(value, list):
        return [ignore_resources(item) for item in value]
    return value


def run_entry(arguments: list[str], env: dict[str, str] | None = None) -> Row:
    # Child error strings can name observed points outside train. Keep them
    # out of the record and propagate the distinct nonzero exit status.
    completed = subprocess.run(
        [sys.executable, "-m", ENTRY, *arguments],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"{arguments[0]} exited {completed.returncode}")
    return cast(Row, json.loads(completed.stdout))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--players", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--published-metrics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if source_commit() != BASE:
        raise ValueError("Baseline must run at the pinned starting commit")
    published_bytes = args.published_metrics.read_bytes()
    if sha256(published_bytes).hexdigest() != PUBLISHED_METRICS_SHA:
        raise ValueError("Historic metrics do not match the baseline digest")
    published = train_view(json.loads(published_bytes), require_only_train=False)
    del published_bytes
    args.output.mkdir(parents=True, exist_ok=True)
    # The stock evaluator uses temporary IPC pickles for whole-match inference.
    # Keep that IPC exclusively in a private RAM filesystem; the only artifact
    # written to disk is the validated train projection below.
    with TemporaryDirectory(prefix="confirmation-e001-", dir="/dev/shm") as ipc:
        raw = run_entry(
            [
                "evaluate",
                "--terminal-mode",
                "unconstrained",
                "--terminal-mode",
                "match_complete",
                "--split",
                "train",
                "--candidate",
                "baseline",
                "--players",
                str(args.players),
                "--terminal-reference",
                str(args.reference),
                "--terminal-reference-sha256",
                REFERENCE_SHA,
                "--data-root",
                str(args.data_root),
            ],
            {**os.environ, "TMPDIR": ipc},
        )
    result = train_view(raw, require_only_train=True)
    normalized = ignore_resources(result)
    if {**published, "commit": BASE} != normalized:
        raise ValueError(
            "The remeasured train metrics or input pins differ from baseline.md"
        )
    write_json(args.output / "baseline-train.json", result)
    write_json(args.output / "published-train.json", published)
    print("Pinned baseline train metrics and input pins match the historical run")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
