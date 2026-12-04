"""Verify the fixed event VLM comparison artifacts and produce its reported metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.contact_tool import parse_contact_tool
from src.tasks.event_vlm.evaluation.format_comparison import compare_formats

from src.tasks.event_vlm.evaluation.inference import candidate_seed
from src.tasks.event_vlm.evaluation.scoring import read_raw, score

SAMPLE_SHA = "edad465068dddc03058b91e29ba05c2a3653de29f16ac55522be7df713afff00"
ORDER_SHA = "f17b0a5a5e89739035cfed11bd2520f738090f0509f2da425dbde02d2bea07ad"
DATA_SHA = "e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db"
ORIGINAL = "35fe95529db7c31462418cdcbab268bacdcda430"
A0 = "47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9"
MERGED = "b08ef053a23f77a69593830315a3a765dcf7e228"
PARSER_FIX = "81d10af716db1dfbcdce83185a507ea939d96f89"

RUNS = (
    ("m1-free", "m1-free-64", 3516, ORIGINAL),
    ("m1-tool", "m1-tool_call-64", 3517, ORIGINAL),
    ("m2-free", "m2-free-64", 3518, ORIGINAL),
    ("m2-clarified", "m2-clarified-64", 3520, ORIGINAL),
    ("m2-tool", "m2-tool_call-64", 3519, ORIGINAL),
    ("m3-free", "m3-free-64", 3521, ORIGINAL),
    ("m3-tool", "m3-tool_call-64-expandable", 3526, MERGED),
    ("m4-free", "baseline-3493", 3493, A0),
    ("m4-clarified", "m4-clarified-64", 3515, ORIGINAL),
    ("m4-tool", "m4-tool_call-64", 3512, ORIGINAL),
    ("m4-thinking-free", "baseline-3501", 3501, A0),
    ("m4-thinking-tool", "m4-thinking-tool_call-64-parser-fix", 3529, PARSER_FIX),
)
COMPARISONS = (
    ("m1-free", "m1-tool"),
    ("m2-free", "m2-clarified"),
    ("m2-free", "m2-tool"),
    ("m3-free", "m3-tool"),
    ("m4-free", "m4-clarified"),
    ("m4-free", "m4-tool"),
    ("m4-thinking-free", "m4-thinking-tool"),
)
ATTEMPTS = {
    "smoke": 3499,
    "smoke-py311": 3503,
    "m3-tool_call-64": 3523,
    "m4-thinking-tool_call-64": 3524,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def compare_saved(saved: Any, rescored: Any, label: str) -> None:
    if isinstance(saved, dict):
        for key, expected in saved.items():
            compare_saved(expected, rescored[key], f"{label}.{key}")
    elif saved != rescored:
        raise ValueError(f"Rescore differs at {label}")


def preflight_seconds(status: dict[str, Any]) -> int:
    start = next(
        event["at"] for event in status["history"] if event["state"] == "preflight"
    )
    times = (
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        for value in (start, status["ended_at"])
    )
    started, ended = times
    return int((ended - started).total_seconds())


def load_artifacts(path: Path) -> dict[str, str]:
    hashes = {}
    for line in (path / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha(path / name) != digest:
            raise ValueError(f"Artifact checksum differs for {path.name}/{name}")
        hashes[name] = digest
    assert {
        "raw.jsonl",
        "metrics.json",
        "run.json",
        "run_request.json",
    } <= hashes.keys()
    return hashes


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("artifacts", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    work, dst = args.artifacts, args.destination
    dst.mkdir(parents=True, exist_ok=True)
    evidence = load(Path(__file__).with_name("verification-inputs.json"))
    extraction = work / "baseline-3493/matched-3484-64.jsonl"
    assert sha(extraction) == SAMPLE_SHA == evidence["extraction_sha256"]
    candidates = {
        json.loads(row)["candidate_id"] for row in extraction.read_text().splitlines()
    }
    assert len(candidates) == 64

    archive_path = evidence["archive"]
    runs, raw, comparisons = {}, {}, {}
    for label, directory, lsf, head in RUNS:
        path = work / directory
        hashes = load_artifacts(path)
        pinned = evidence["runs"][label]
        if (
            hashes != pinned["sha256"]
            or head != pinned["head"]
            or lsf != pinned["lsf_job_id"]
        ):
            raise ValueError(f"Recorded identity or hashes differ for {label}")
        runtime = load(path / "run.json")
        request = load(path / "run_request.json")
        rows = read_raw(path / "raw.jsonl")
        metrics = score(rows)
        compare_saved(load(path / "metrics.json"), metrics, label)
        assert len(rows) == runtime["count"] == 64
        assert {row.candidate_id for row in rows} == candidates
        assert {row.dataset_sha256 for row in rows} == {DATA_SHA}
        assert runtime["candidate_order_sha256"] == ORDER_SHA
        if runtime["generation"]["enable_thinking"]:
            assert all(
                row.request_seed == candidate_seed(0, row.candidate_id) for row in rows
            )
        if label.endswith("-tool"):
            assert metrics["overall"]["status_counts"]["parse_error"] == 0
            for row in rows:
                answer = (
                    row.final_answer if row.generation.enable_thinking else row.text
                )
                assert answer is not None and answer.count("<tool_call>") == 1
                assert row.finish_reason == "stop" and row.stop_token_id is not None
                assert row.tool_parser_mismatch is False
                if row.generation.enable_thinking:
                    assert row.thinking_end_token_id == 248069
                parse_contact_tool(answer)
        status_file = path / "drive-status.json"
        if status_file.exists():
            status = load(status_file)
            assert status["state"] == "completed" and status["exit_code"] == 0
            assert status["git"]["commit"] == head and int(status["lsf_job_id"]) == lsf
            prefix = status["outputs"]["drive_path"]
            if label == "m4-thinking-free":
                model_dir = "M4-thinking-pilot"
            else:
                model_dir = f"{label[:2].upper()}-{rows[0].generation.answer_format}"
            output = f"{prefix}/{model_dir}"
            record = status["drive_record"]
            run_id = status["run_id"]
            seconds = preflight_seconds(status)
            uv_lock_sha = status["git"]["uv_lock_sha256"]
            resumed_from = status["resume_of"]
        else:
            assert lsf == 3493
            output = f"{archive_path}/m4-free-lsf3493"
            record = run_id = seconds = uv_lock_sha = resumed_from = None

        runs[label] = {
            "head": head,
            "lsf": lsf,
            "run_id": run_id,
            "runtime": runtime,
            "hashes": hashes,
            "results": metrics,
            "drive_record": record,
            "drive_output": output,
            "preflight_seconds": seconds,
            "uv_lock_sha256": uv_lock_sha,
            "resume_of": resumed_from,
            "request": {
                key: request[key]
                for key in (
                    "model_files_sha256",
                    "dataset_sha256",
                    "candidate_order_sha256",
                    "input",
                )
                if key in request
            },
        }
        if label.endswith("-tool"):
            first = rows[0].final_answer or rows[0].text
            runs[label]["first_call"] = first.strip()
            runs[label]["stop_ids"] = dict(
                Counter(str(row.stop_token_id) for row in rows)
            )
        raw[label] = rows
        print(lsf, label, metrics["overall"]["status_counts"])

    for baseline, variant in COMPARISONS:
        result = compare_formats(raw[baseline], raw[variant])
        path = dst / f"{variant}-vs-{baseline}.json"
        write(path, result)
        comparisons[variant] = {
            "reference": baseline,
            "file": path.name,
            "sha256": sha(path),
            "transitions": result["transitions"],
            "by_source_transitions": result["by_source_transitions"],
        }
    attempts = {}
    for key, lsf in ATTEMPTS.items():
        status = load(work / "attempts" / f"{key}.json")
        assert int(status["lsf_job_id"]) == lsf
        assert status["drive_record"] == evidence["attempts"][key]["drive_record"]
        attempts[str(lsf)] = {
            "state": status["state"],
            "reason": status["reason"],
            "preflight_seconds": preflight_seconds(status),
            "head": status["git"]["commit"],
            "drive_record": status["drive_record"],
            "run_id": status["run_id"],
            "uv_lock_sha256": status["git"]["uv_lock_sha256"],
        }
    assert (
        runs["m3-tool"]["runtime"]["model_files_sha256"]
        == "10f0eb13cf330364242eb1b3eaf976ea2c1bbdcd1fb08e8ade9150e68b9478e4"
    )
    assert (
        runs["m4-thinking-tool"]["runtime"]["model_files_sha256"]
        == "bf3212a2c19525a43abcaa1d65397cb85936dd51ad19f50031e3f50b2580eb1d"
    )
    assert runs["m4-thinking-free"]["runtime"]["candidate_order_sha256"] == ORDER_SHA
    write(
        dst.parent / "verified-results-64.json",
        {
            "schema_version": 1,
            "sample_sha256": SAMPLE_SHA,
            "candidate_order_sha256": ORDER_SHA,
            "dataset_sha256": DATA_SHA,
            "comparison_path": archive_path,
            "runs": runs,
            "comparisons": comparisons,
            "attempts": attempts,
        },
    )
    print(
        f"Verified {len(runs)} conditions, 64 rows each, and {len(comparisons)} paired comparisons."
    )


if __name__ == "__main__":
    main()
