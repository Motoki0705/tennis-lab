"""Freeze the official test reference, then invoke the pinned comparison CLI once."""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from compare_validation import sha256
from turn2_validation import AUDIT, AUDIT_SHA, read
from turn3_eval import validation_metrics as reference
from turn3_validation import specifications
from turn5_heading_parity import FIELDS, MAIN, ROOT, reference_files

from src.tennis_scene.evaluation.body_placement import heading
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.player_motion_refinement.artificial import GAP_FRAMES
from src.tennis_scene.player_motion_refinement.v5_replay import (
    FACES_SHA256,
    load_replay,
    read_manifest,
)
from src.tennis_scene.player_motion_refinement.validation import (
    verify_validation_record,
)
from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT

HEAD = "4004ac4acaf086a8511c62695fb6c29200720387"
SRC_SHA = "c11bca37007d3062f357b57102946cdade678b6ddf9ea2945fe08f47e60281e8"
DRAFT_SHA = "47e93ff80358a51df17dee35900240b97e19185c481afb22835609c0aab63896"
EVIDENCE_SHA = "f17f3444c90ce3998f5054e4f7c2d02c65ca53fa06637397375f50aeb5cfc476"
EVAL_SHA = "6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609"
BENCHMARK_SHA = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
PREREG_URL = (
    "https://github.com/Motoki0705/tennis-lab/issues/2743#issuecomment-7272594129"
)
PREREG_AT = "2026-11-30T08:11:31Z"
CONDITIONS = ("E0", "E1", "E2", "E4", "E5", "E6")
CLIP_NUMBERS = (4, 19, 27, 28, 37, 40, 43, 48, 53, 56, 64)
DRAFT = ROOT / "validation-record-draft.json"
MANIFEST = ROOT / "evaluation-manifest.json"
CLI_OUT = ROOT / "turn6-test-cli"
REF_OUT = ROOT / "turn6-test-reference"
ATTEMPT = ROOT / "turn6-test-attempt.json"


def planned_test(args):
    marker = ROOT / "turn6-preregistration.json"
    prereg = read(marker)
    if (
        prereg["html_url"] != PREREG_URL
        or prereg["created_at"] != PREREG_AT
        or prereg["updated_at"] != PREREG_AT
        or datetime.now(UTC) <= datetime.fromisoformat(PREREG_AT)
        or any(
            pin not in prereg["body"]
            for pin in (
                HEAD,
                SRC_SHA,
                DRAFT_SHA,
                EVIDENCE_SHA,
                EVAL_SHA,
                BENCHMARK_SHA,
                MAIN,
            )
        )
    ):
        raise ValueError("The pinned parent preregistration could not be verified")
    if any(path.exists() for path in (ATTEMPT, CLI_OUT, REF_OUT)):
        raise FileExistsError("The preregistered test already has an attempt or output")
    if source_commit() != HEAD or subprocess.check_output(
        ["git", "status", "--porcelain=v1"], cwd=PROJECT_ROOT
    ):
        raise ValueError("The test requires the clean preregistered source checkout")
    evidence = read(ROOT / "validation-record-draft-evidence.json", EVIDENCE_SHA)
    if evidence["reference"]["main_merge_commit"] != MAIN:
        raise ValueError("Unexpected preregistered geometry reference")
    evaluator = "turn3_eval/validation_metrics.py"
    read_sha = evidence["evaluation_sources_sha256"]
    if sha256(ROOT / evaluator) != read_sha[evaluator]:
        raise ValueError("The validation mask adapter has changed")
    files = reference_files(HEAD)
    if any(not file["matches_turn3"] for file in files.values()):
        raise ValueError("The heading contract changed after validation")

    benchmark = args.benchmark.resolve()
    manifest = read_manifest(benchmark, MANIFEST)
    entries = [
        row for row in manifest["clips"] if row["clip_id"] in manifest["splits"]["test"]
    ]
    ids = [row["clip_id"] for row in entries]
    expected_ids = [f"video_000/clip_{number:03}" for number in CLIP_NUMBERS]
    if (
        ids != expected_ids
        or manifest["splits"]["test"] != expected_ids
        or any(row["split"] != "test" for row in entries)
        or tuple(manifest["artificial_gap_frames"]) != GAP_FRAMES
    ):
        raise ValueError("The fixed test clip list or perturbations changed")
    code = document_digest(source_digests(PROJECT_ROOT / "src"))
    if (
        code != SRC_SHA
        or sha256(MANIFEST) != EVAL_SHA
        or sha256(benchmark / "manifest.json") != BENCHMARK_SHA
        or sha256(args.faces.resolve()) != FACES_SHA256
    ):
        raise ValueError("Source or inputs differ from preregistration")
    specs = specifications()
    settings = {
        "benchmark_manifest_sha256": BENCHMARK_SHA,
        "evaluation_manifest_sha256": EVAL_SHA,
        "faces_sha256": FACES_SHA256,
        "code_sha256": code,
        "configurations": {name: json_value(specs[name]) for name in CONDITIONS},
        "seed": 2743,
        "device": "cpu",
        "torch_threads": 2,
        "clip_ids": ids,
    }
    verified = verify_validation_record(DRAFT, DRAFT_SHA, settings)
    if verified["status"] != "matched":
        raise ValueError("Expected a matched validation record before opening test")

    audit = read(AUDIT, AUDIT_SHA)
    for clip_id in ids:
        tag = Path(clip_id).name
        if (
            clip_id not in audit["trace_files"]
            or not (args.trace / tag / "stages.npz").is_file()
            or not (args.tracks / clip_id / "scene.json").is_file()
        ):
            raise FileNotFoundError(
                f"Required frozen replay input is missing for {clip_id}"
            )
    argv = [
        sys.executable,
        "-m",
        "src.tennis_scene.player_motion_refinement",
        "--split",
        "test",
        "--benchmark",
        str(benchmark),
        "--manifest",
        str(MANIFEST),
        "--tracks",
        str(args.tracks.resolve()),
        "--faces",
        str(args.faces.resolve()),
        "--output",
        str(CLI_OUT),
        "--validation-record",
        str(DRAFT),
        "--validation-record-sha256",
        DRAFT_SHA,
        "--seed",
        "2743",
        "--cpu-threads",
        "2",
        "--one-euro-cutoff-hz",
        "2",
        "--one-euro-beta",
        "0.7",
        "--a2-window-s",
        "0.15",
        "--a2-strength-s4",
        "1e-6",
        "--gp-context-frames",
        "3",
        "--gp-length-s",
        "0.08",
        "--gp-noise-ratio",
        "0.01",
    ]
    for name in CONDITIONS:
        argv.extend(["--config", name])
    receipt = {
        "preregistration_url": PREREG_URL,
        "preregistered_at_utc": PREREG_AT,
        "preregistration_snapshot_sha256": sha256(marker),
        "source_head": HEAD,
        "src_sha256": SRC_SHA,
        "validation_record": verified,
        "settings": settings,
        "reference_files": files,
        "stage_audit_sha256": AUDIT_SHA,
        "argv": argv,
        "script_sha256": sha256(Path(__file__)),
    }
    return benchmark, entries, audit, receipt


def freeze_reference(args, benchmark, entries, audit, receipt):
    started = perf_counter()
    rows = []
    with TemporaryDirectory(prefix=".turn6-reference-", dir=ROOT) as scratch:
        stage = Path(scratch) / "reference"
        stage.mkdir()
        for entry in entries:
            clip_id = entry["clip_id"]
            tag = Path(clip_id).name
            clip = load_replay(benchmark, entry, args.tracks, HEAD, SRC_SHA)
            columns, row = reference.heading_reference(
                clip,
                entry,
                args.trace / tag / "stages.npz",
                audit["trace_files"][clip_id],
                audit,
                heading,
            )
            del clip
            path = stage / f"{tag}.npz"
            np.savez_compressed(path, **{field: columns[field] for field in FIELDS})
            with np.load(path, allow_pickle=False) as saved:
                for field in FIELDS:
                    if (
                        reference.hash_array(saved[field], row[field]["dtype"])
                        != row[field]
                    ):
                        raise ValueError(
                            f"Readback differs from frozen {clip_id} {field}"
                        )
            rows.append({**row, "npz_sha256": sha256(path)})
            print(f"{clip_id} reference arrays frozen", flush=True)
        stamp = datetime.now(UTC).isoformat()
        write_json_atomic(
            stage / "heading-array-sha256.json",
            {
                "split": "test",
                "frozen_at_utc": stamp,
                "definition": reference.ARRAY_HASH_DEFINITION,
                "reference": {
                    "main_merge_commit": MAIN,
                    "contract_commit": reference.MASK_CONTRACT_HEAD,
                    "face_rule": heading.FaceRule.NOSE_EARS.value,
                    "scoring_mask": "heading_score_mask",
                    "files": receipt["reference_files"],
                },
                "evaluation_manifest_sha256": EVAL_SHA,
                "stage_audit_sha256": AUDIT_SHA,
                "clips": rows,
                "elapsed_s": perf_counter() - started,
            },
        )
        stage.rename(REF_OUT)
    return stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "tracks", "faces", "trace"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    benchmark, entries, audit, receipt = planned_test(args)
    print("Preregistered CLI validation record matched", flush=True)
    if args.check_only:
        write_json_atomic(ROOT / "turn6-test-preflight.json", receipt)
        return

    receipt["test_attempt_at_utc"] = datetime.now(UTC).isoformat()
    with ATTEMPT.open("x", encoding="utf-8") as no_retry:
        json.dump(receipt, no_retry, ensure_ascii=False, sort_keys=True, indent=2)
        no_retry.write("\n")
    receipt["reference_frozen_at_utc"] = freeze_reference(
        args, benchmark, entries, audit, receipt
    )
    receipt["reference_array_manifest_sha256"] = sha256(
        REF_OUT / "heading-array-sha256.json"
    )
    receipt["cli_started_at_utc"] = datetime.now(UTC).isoformat()
    write_json_atomic(ATTEMPT, receipt)
    subprocess.run(receipt["argv"], cwd=PROJECT_ROOT, check=True)
    metrics_path = CLI_OUT / "metrics.json"
    result = read(metrics_path)
    if (
        result["split"] != "test"
        or result["code_commit"] != HEAD
        or result["validation_record"] != receipt["validation_record"]
        or any(result[key] != value for key, value in receipt["settings"].items())
    ):
        raise ValueError(
            "The published CLI output does not match the preregistered test"
        )
    receipt["cli_metrics_sha256"] = sha256(metrics_path)
    receipt["finished_at_utc"] = datetime.now(UTC).isoformat()
    receipt["elapsed_s"] = perf_counter() - started
    write_json_atomic(ATTEMPT, receipt)
    print(f"Fixed test completed in {receipt['elapsed_s']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
