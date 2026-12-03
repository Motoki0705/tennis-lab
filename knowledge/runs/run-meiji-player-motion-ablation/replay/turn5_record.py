"""Pin the merged code in the validation record once all reference arrays match."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_validation import sha256
from turn2_validation import read
from turn3_eval.validation_metrics import hash_array
from turn3_validation import specifications
from turn5_heading_parity import FIELDS, MAIN, PRIOR_ARRAY_LIST_SHA, ROOT

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.player_motion_refinement.artificial import GAP_FRAMES
from src.tennis_scene.player_motion_refinement.v5_replay import (
    FACES_SHA256,
    read_manifest,
)
from src.tennis_scene.player_motion_refinement.validation import (
    verify_validation_record,
)
from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT

TURN4_DRAFT = "533729de3b658ffe266314e1b7ace6035ed58d0cd7c274c6b3c05dbffc1c9af0"
TURN4_EVIDENCE = "ba4ef79a560fe94ea462fca1fde5ac76c38a4064e4880e830d4a5ab12f926b06"
DECISIONS = "ad99f7faba9739b24d324e8dd1071033b3397fb17bf29fd1d3a5f146b4c766cf"
CONFIGS = ("E0", "E1", "E2", "E4", "E5", "E6")


def original(name, expected_sha):
    path = ROOT / f"{name}.json"
    archive = ROOT / f"{name}-turn4.json"
    if not archive.exists():
        read(path, expected_sha)
        archive.write_bytes(path.read_bytes())
    return path, read(archive, expected_sha)


def confirm_parity(output, manifest):
    path = output / "parity.json"
    result = read(path)
    clips = manifest["splits"]["val"]
    arrays_path = output / "heading-array-sha256.json"
    arrays = read(arrays_path, result["merged_arrays_manifest_sha256"])
    if (
        result["split"] != "val"
        or len(clips) != 11
        or [row["clip_id"] for row in result["clips"]] != clips
        or [row["clip_id"] for row in arrays["clips"]] != clips
        or (result["total_arrays"], result["matched_arrays"]) != (22, 22)
        or result["previous_arrays_manifest_sha256"] != PRIOR_ARRAY_LIST_SHA
        or result["reference"]["main_merge_commit"] != MAIN
        or result["reference"] != arrays["reference"]
        or result["comparison_branch_head"] != source_commit()
    ):
        raise ValueError("The merged validation reference has not passed full parity")
    previous = read(
        ROOT / "turn3-formal/heading-array-sha256.json", PRIOR_ARRAY_LIST_SHA
    )
    for check, new, old in zip(
        result["clips"], arrays["clips"], previous["clips"], strict=True
    ):
        if not check["same_row_axes"] or any(
            new[key] != old[key] for key in ("clip_id", "raw_player_ids", "frames")
        ):
            raise ValueError("The reference clip or row order changed")
        filename = f"{Path(new['clip_id']).name}.npz"
        with np.load(output / filename, allow_pickle=False) as archive:
            for key in FIELDS:
                if not (
                    check[key]["match"]
                    and hash_array(archive[key], old[key]["dtype"])
                    == old[key]
                    == new[key]
                ):
                    raise ValueError(f"Reference array changed: {new['clip_id']} {key}")
    return path, result, arrays_path


def assert_refuses(path, pin, settings, expected_text):
    try:
        verify_validation_record(path, pin, settings)
    except ValueError as exc:
        if expected_text in str(exc):
            return
        raise
    raise ValueError(f"Validation preflight incorrectly accepted {expected_text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "faces", "parity"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    manifest_path = ROOT / "evaluation-manifest.json"
    manifest = read_manifest(benchmark, manifest_path)
    parity_path, result, arrays_path = confirm_parity(args.parity.resolve(), manifest)
    code = document_digest(source_digests(PROJECT_ROOT / "src"))
    faces = sha256(args.faces.resolve())
    if (
        code != result["code_sha256"]
        or faces != FACES_SHA256
        or tuple(manifest["artificial_gap_frames"]) != GAP_FRAMES
        or sha256(manifest_path) != result["evaluation_manifest_sha256"]
        or sha256(benchmark / "manifest.json") != result["benchmark_manifest_sha256"]
    ):
        raise ValueError("Comparison source or inputs differ from the parity run")

    draft_path, draft = original("validation-record-draft", TURN4_DRAFT)
    evidence_path, evidence = original(
        "validation-record-draft-evidence", TURN4_EVIDENCE
    )
    read(ROOT / evidence["validation_decisions_relative_path"], DECISIONS)
    # Only manifest IDs are used here. No test media or metric path is resolved.
    test_ids = set(manifest["splits"]["test"])
    selected = [
        row["clip_id"] for row in manifest["clips"] if row["clip_id"] in test_ids
    ]
    specs = specifications()
    settings = {
        "benchmark_manifest_sha256": result["benchmark_manifest_sha256"],
        "evaluation_manifest_sha256": result["evaluation_manifest_sha256"],
        "faces_sha256": faces,
        "code_sha256": code,
        "configurations": {name: json_value(specs[name]) for name in CONFIGS},
        "seed": 2743,
        "device": "cpu",
        "torch_threads": 2,
        "clip_ids": selected,
    }
    previous_code = draft["settings"]["code_sha256"]
    if {**draft["settings"], "code_sha256": code} != settings or code == previous_code:
        raise ValueError("A frozen setting changed beyond the expected source digest")
    draft["settings"] = settings
    with TemporaryDirectory(prefix=".turn5-record-", dir=ROOT) as tmp:
        staged = Path(tmp) / draft_path.name
        write_json_atomic(staged, draft)
        digest = sha256(staged)
        cli = verify_validation_record(staged, digest, settings)
        assert_refuses(staged, TURN4_DRAFT, settings, "pinned digest")
        assert_refuses(
            staged, digest, {**settings, "code_sha256": previous_code}, "code_sha256"
        )
        assert_refuses(
            staged,
            digest,
            {**settings, "evaluation_manifest_sha256": "0" * 64},
            "evaluation_manifest_sha256",
        )
        incompatible = deepcopy(settings)
        incompatible["configurations"]["E6"]["gp"]["context_frames_per_side"] += 1
        assert_refuses(staged, digest, incompatible, "configurations")
        if sha256(draft_path) not in (TURN4_DRAFT, digest):
            raise ValueError(
                "Validation record changed while the merged preflight was running"
            )
        staged.replace(draft_path)

    evidence.update(
        {
            "draft_sha256": digest,
            "comparison_commit": result["comparison_branch_head"],
            "comparison_code_sha256": code,
            "reference": result["reference"],
            "cli_verification": cli,
            "mask_arrays_relative_path": str(arrays_path.relative_to(ROOT)),
            "mask_arrays_sha256": result["merged_arrays_manifest_sha256"],
            "heading_parity_relative_path": str(parity_path.relative_to(ROOT)),
            "heading_parity_sha256": sha256(parity_path),
            "test_start_preflight": {
                "manifest_hashes_verified": True,
                "clip_scope": "frozen test metadata only",
                "test_clip_inputs_opened": 0,
                "test_run_started": False,
                "rejects": [
                    "old record SHA-256",
                    "old source digest",
                    "wrong manifest digest",
                    "different E6 settings",
                ],
                "status": "matched; parent preregistration pending",
            },
            "status": "merged reference verified; ready for parent preregistration",
        }
    )
    evidence["evaluation_sources_sha256"].update(
        {
            Path(__file__).name: sha256(Path(__file__)),
            "turn5_heading_parity.py": result["script_sha256"],
        }
    )
    write_json_atomic(evidence_path, evidence)
    print(
        f"validation record {digest}; sidecar {sha256(evidence_path)}; CLI {cli['status']}"
    )
    print(f"comparison code {code}; 22 reference arrays identical")


if __name__ == "__main__":
    main()
