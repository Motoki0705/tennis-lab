"""Verify the recorded queue result and its published files without another model run."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

IMPLEMENTATION = "f312ea206473d4c8aaac9c60bd28cdd54940d5ae"
JOB = "0-8203177069340718550_2026-12-09T13-28-50-659281449Z_1130405_i3786-combined-full"
REFERENCE_MANIFEST = "d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d"
GENERATED_MANIFEST = "b6a76bb38d799e35e2c32194d606df947f5c7d4972333670bcb72799771e74c2"
CLIPS = ("clip_000", "clip_001", "clip_033")
REPORTS = {
    "acceptance.json": "cf6cf811fbff62a6ba9987f2b1c9c6270699e339fee745bf1027b0a3bc4c71ae",
    "scratch-audit.json": "48e861a5848e7434b4cc70c134b26cd3743f6bbbde2c14e52aa3749d58e37f80",
    ".match_001-build/progress.json": "dcf5cb002765ab24f7ce731a2b20d193cd28c848e54c6491483c451e2618ec96",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise ValueError("Evidence is not a JSON object")
    return result


def verify_queue() -> None:
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
    ).strip()
    queue = Path(common).parent / ".training_queue"
    execution = load_json(queue / "repro" / JOB / "run.json")
    state = load_json(queue / "control/completions" / f"{JOB}.json")
    require(execution["commit"] == IMPLEMENTATION, "Queue used a different implementation")
    require(state["state"] == "done", "Queue job did not finish successfully")

    log = (queue / "logs" / f"{JOB}.log").read_text()
    require("match_pipeline exit=0" in log and "SHA256SUMS exit=0" in log, "Missing verify exits")
    access = [
        json.loads(line)["annotation_access_audit"]
        for line in log.splitlines()
        if line.startswith('{"annotation_access_audit":')
    ]
    require(
        access == [{"commands": 182, "logs": 3, "malformed": 0, "protected_references": 0}],
        "Annotation access audit differs",
    )


def verify_outputs(run: Path, reference: Path) -> dict[str, Any]:
    for name, expected in REPORTS.items():
        require(digest(run / name) == expected, f"Changed evidence: {name}")

    match = run / "match_001"
    require(digest(reference / "manifest.json") == REFERENCE_MANIFEST, "Reference manifest changed")
    require(digest(match / "manifest.json") == GENERATED_MANIFEST, "Generated manifest changed")
    listed = {
        line.split("  ", 1)[1]
        for line in (match / "SHA256SUMS").read_text().splitlines()
    }
    physical = {
        path.relative_to(match).as_posix() for path in match.rglob("*") if path.is_file()
    }
    require(len(listed) == 2257 and physical == listed | {"SHA256SUMS"}, "File inventory differs")
    require(not any(path.endswith(".lock") for path in physical), "Runtime lock remains")

    build = run / ".match_001-build"
    progress = load_json(build / "progress.json")
    require(progress["identity"]["code"][0] == IMPLEMENTATION, "Progress code differs")
    stages = progress["stages"]
    require(
        len(stages) == 23 and all(stage["status"] == "complete" for stage in stages.values()),
        "Progress stages differ",
    )
    scratch = load_json(run / "scratch-audit.json")["summary"]
    require(
        scratch["completed_annotation_receipts"] == 3
        and scratch["remaining_completed_workdirs"] == []
        and scratch["original_tmp_files_changed"] == 0,
        "Scratch audit differs",
    )
    acceptance = load_json(run / "acceptance.json")
    require(
        acceptance["inventory"] == {"physical_files": 2258, "locks": 0, "unreferenced_files": 0},
        "Publication inventory audit differs",
    )
    paths = load_json(Path(__file__).parent / "format-differences.json")
    for kind, rows in paths.items():
        observed = acceptance["format"][kind]
        if kind == "changed_contracts":
            require(
                [row["path_pattern"] for row in rows] == [row["path_pattern"] for row in observed],
                "Recorded format-difference paths differ",
            )
        else:
            require(rows == observed, f"Format report differs: {kind}")

    for clip in CLIPS:
        root = build / "ai_annotation"
        receipt = load_json(root / f"{clip}.receipt.json")
        require(not (root / clip).exists(), f"{clip} scratch directory remains")
        require(receipt["details"]["attempts"] == 1, f"{clip} attempt count differs")
        for kind in ("ball_events", "ball_positions"):
            annotation = match / "ai_annotation" / kind / f"{clip}.json"
            require(digest(annotation) == receipt["outputs"][kind], f"{clip} changed {kind}")
        require(
            acceptance["quality"][clip]["events"]["service_match"],
            f"{clip} serve attempt differs",
        )
    return {
        "completed_stages": len(stages),
        "physical_files": len(physical),
        "verified_annotations": 2 * len(CLIPS),
        "remaining_completed_workdirs": 0,
        "runtime_locks": 0,
        "unreferenced_files": 0,
        "format_extra_paths": len(paths["extra_file_patterns"]),
        "format_missing_paths": len(paths["missing_file_patterns"]),
        "format_changed_contracts": len(paths["changed_contracts"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    verify_queue()
    print(json.dumps(verify_outputs(args.run, args.reference), sort_keys=True))


if __name__ == "__main__":
    main()
