"""Run the preregistered development and fixed test batches."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time
from typing import Any

from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.paths import PROJECT_ROOT

from .conditions import CONDITIONS, prepare_players
from .measure import CONDITION_SECONDS, HERE, REFERENCE_PINS, WEIGHTS
from .report import summarize

PLAN = "101db767b6009834fd64e80ae1493e6d437afc8a"
TOTAL_CPU_SECONDS = 45 * 60
DATASET = PROJECT_ROOT / "data/tennis_multiview/processed/meiji_4cam"
SELECTION = HERE / "selection.json"


def write_json(path: Path, record: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            record,
            stream,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=PROJECT_ROOT)


def snapshot() -> dict[str, Any]:
    if git("status", "--porcelain", "--", "src", str(HERE)):
        raise ValueError("Commit the inference code and run scripts before measuring")
    return {
        "source_tree": git("rev-parse", "HEAD:src").decode().strip(),
        "run_sources": {
            name: file_hash(HERE / name)
            for name in (
                "ablate.py",
                "conditions.py",
                "measure.py",
                "report.py",
                "plan.md",
            )
        },
    }


def cpu_seconds() -> float:
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time() + children.ru_utime + children.ru_stime


def run_batch(output: Path, *, development: Path | None = None) -> None:
    started = monotonic()
    final = development is not None
    source = snapshot()
    head = source_commit()
    selection = None
    spent = 0.0
    if development is not None:
        fixed = git("show", f"HEAD:{SELECTION.relative_to(PROJECT_ROOT).as_posix()}")
        selection = json.loads(fixed)
        expected = make_selection(development)
        if selection != expected or selection["sources"] != source:
            raise ValueError(
                "The committed selection, development reports or inference source changed"
            )
        players = development / "players"
        pins = selection["player_inputs"]
        spent = selection["development_cpu_seconds"]
        write_json(
            development / "test-start.json",
            {"head": head, "selection": sha256(fixed).hexdigest()},
        )

    output.mkdir(parents=True, exist_ok=False)
    if not final:
        players = output / "players"
        players.mkdir()
        pins = prepare_players(DATASET, players)
        write_json(players / "pins.json", pins)
    verify_players(players, pins)
    reports = {}
    receipts = {}
    environment = {
        **os.environ,
        **dict.fromkeys(
            (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            "1",
        ),
    }
    # Check parity first, before committing resources to the other comparisons.
    order = ("wrists-auto", *(key for key in CONDITIONS if key != "wrists-auto"))
    for name in order:
        if spent + cpu_seconds() + CONDITION_SECONDS > TOTAL_CPU_SECONDS:
            raise RuntimeError(
                f"{name}: next condition can exceed the total CPU budget"
            )
        partial = output / f"{name}.partial"
        print(f"Starting {name}", flush=True)
        with partial.open("xb") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    f"{__package__}.measure",
                    name,
                    str(DATASET),
                    str(players),
                    "--started",
                    str(monotonic()),
                    *(["--selection", str(SELECTION)] if final else []),
                ],
                cwd=PROJECT_ROOT,
                env=environment,
                stdout=stream,
                check=True,
                timeout=CONDITION_SECONDS + 1,
            )
        path = output / f"{name}.json"
        partial.rename(path)
        report = read_json(path)
        if report["source_head"] != head or report["condition"] != asdict(
            CONDITIONS[name]
        ):
            raise ValueError(f"{name}: run source or condition changed")
        execution = report["execution"]
        print(f"Finished {name}: {execution}", flush=True)
        reports[name] = report
        receipts[name] = {
            "sha256": file_hash(path),
            "execution": execution,
            "input_sha256": report["input_sha256"],
        }
    write_json(
        output / "batch.json",
        {
            "schema_version": 1,
            "head": head,
            "plan_commit": PLAN,
            "sources": source,
            "scope": "final" if final else "development",
            "weights": WEIGHTS,
            "player_inputs": pins,
            "conditions": receipts,
            "c18_stable_sha256": reports["wrists-auto"]["c18_stable_sha256"],
            "cpu_seconds": cpu_seconds(),
            "wall_seconds": monotonic() - started,
            "comparisons": summarize(reports, final),
        },
    )


def verify_players(players: Path, pins: dict[str, str]) -> None:
    if read_json(players / "pins.json") != pins or any(
        file_hash(players / filename) != digest for filename, digest in pins.items()
    ):
        raise ValueError("Player candidates differ from their pinned bytes")


def make_selection(development: Path) -> dict[str, Any]:
    batch = read_json(development / "batch.json")
    if (
        batch["scope"] != "development"
        or batch["plan_commit"] != PLAN
        or set(batch["conditions"]) != set(CONDITIONS)
        or tuple(batch["weights"]) != WEIGHTS
    ):
        raise ValueError("Expected all preregistered development reports")
    conditions = batch["conditions"]
    for name, receipt in conditions.items():
        path = development / f"{name}.json"
        if file_hash(path) != receipt["sha256"]:
            raise ValueError(f"Changed development report: {name}")
    verify_players(development / "players", batch["player_inputs"])
    return {
        "schema_version": 1,
        "plan_commit": PLAN,
        "development_head": batch["head"],
        "sources": batch["sources"],
        "development_cpu_seconds": batch["cpu_seconds"],
        "development_batch_sha256": file_hash(development / "batch.json"),
        "player_inputs": batch["player_inputs"],
        "reference_pins": REFERENCE_PINS,
        "weights": list(WEIGHTS),
        "conditions": {
            name: {
                "configuration": asdict(CONDITIONS[name]),
                "input_sha256": receipt["input_sha256"],
            }
            for name, receipt in conditions.items()
        },
        "development_passed": {
            name: row["passes_development"]
            for name, row in batch["comparisons"].items()
            if row["kind"] == "input"
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("development").add_argument("output", type=Path)
    phases.add_parser("freeze").add_argument("development", type=Path)
    final = phases.add_parser("final")
    final.add_argument("development", type=Path)
    final.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        selection = make_selection(args.development)
        if selection["sources"] != snapshot():
            raise ValueError("Freeze the development source before scoring test")
        write_json(SELECTION, selection)
        print(SELECTION)
    elif args.phase == "development":
        run_batch(args.output.resolve())
    else:
        run_batch(args.output.resolve(), development=args.development.resolve())


if __name__ == "__main__":
    main()
