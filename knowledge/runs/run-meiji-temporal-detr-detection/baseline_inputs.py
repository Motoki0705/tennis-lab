"""Read the published control predictions and stage the pinned Co-DINO release."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from protocol import (
    BASELINE_CONDITIONS,
    BASELINE_RUN,
    EVALUATION_BOXES,
    EVALUATION_ID,
    EVALUATION_IMAGES,
    EVALUATION_SHA256,
    prediction_rows,
)

from src.tennis_scene.evaluation.player_pose.bundle import pinned_file
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, Predictions
from src.utils.checksum import dual_sha256

CODINO_PR = 3197
CODINO_COMMIT = "3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03"
CODINO_EVIDENCE_PATH = (
    "knowledge/runs/run-meiji-codetr-dinov3-detection/stage1-evidence.json"
)
CODINO_EVIDENCE_SHA256 = (
    "4c4fb7a947627881bbecb8a52895e20406b9ee90bedce80698d727c98c4543dc"
)
CODINO_CONDITIONS = (("codino-swin-l", "pt16"), ("codino-vit-l", "pt16"))


@dataclass(frozen=True)
class BaselineRows:
    predictions: dict[FrameKey, Predictions]
    receipt: dict[str, Any]
    evidence: dict[str, Any]


def legacy_evidence() -> tuple[str, dict[tuple[str, str], dict[str, Any]]]:
    path = BASELINE_RUN / "comparison-evidence.json"
    evidence_sha256 = dual_sha256(path)
    evidence = json.loads(path.read_bytes())
    evaluation = evidence["evaluation"]
    if (evaluation["id"], evaluation["sha256"]) != (
        EVALUATION_ID,
        EVALUATION_SHA256,
    ):
        raise ValueError("Baseline evidence uses a different scoring cohort")
    records = {(row["model_id"], row["backend"]): row for row in evidence["conditions"]}
    return evidence_sha256, records


def _codino_records(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    evidence = json.loads(
        pinned_file(
            path, {"path": "stage1-evidence.json", "sha256": CODINO_EVIDENCE_SHA256}
        ).read_bytes()
    )
    if (
        evidence["benchmark_manifest_sha256"] != EVALUATION_SHA256
        or evidence["accuracy_images"] != EVALUATION_IMAGES
        or evidence["eligible_reference_boxes"] != EVALUATION_BOXES
    ):
        raise ValueError("Co-DINO evidence uses a different scoring cohort")
    records = {}
    for model, backend in CODINO_CONDITIONS:
        (job,) = [
            row
            for row in evidence["queue_jobs"]
            if row["stage"] == "pt16-accuracy" and row["model"] == model
        ]
        if job["queue_state"] != "done" or job["exit_code"] != 0:
            raise ValueError(f"Co-DINO accuracy did not complete for {model}")
        case = evidence["pt16"][model]
        records[model, backend] = {
            "predictions": case["predictions"],
            "accuracy": job["receipt"],
            "published_recall": case["accuracy"]["recall_by_iou"],
            "score_policy": "Official query and Soft-NMS output rows",
            "soft_nms_min_decayed_score": 0.001,
            "added_score_cutoff": None,
            "provenance": {
                "repository_pr": CODINO_PR,
                "commit": CODINO_COMMIT,
                "execution_head": evidence["execution_head"],
                "evidence_path": CODINO_EVIDENCE_PATH,
                "evidence_sha256": CODINO_EVIDENCE_SHA256,
                "queue_job_id": job["job_id"],
            },
        }
    return records


def stage_codino(source: Path, destination: Path) -> None:
    """Copy only the two published cases and their receipts, checking both copies."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".codino-", dir=destination.parent) as tmp:
        staging = Path(tmp) / "archive"
        staging.mkdir()
        document = subprocess.check_output(
            ["git", "show", f"{CODINO_COMMIT}:{CODINO_EVIDENCE_PATH}"]
        )
        (staging / "stage1-evidence.json").write_bytes(document)
        for record in _codino_records(staging).values():
            for key in ("predictions", "accuracy"):
                pin = record[key]
                original = pinned_file(source, pin)
                target = staging / pin["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                verified = pinned_file(staging, pin)
                if verified.stat().st_size != pin["bytes"]:
                    raise ValueError(f"Co-DINO archive byte count differs: {verified}")
        staging.rename(destination)


def open_baseline(
    model: str,
    backend: str,
    expected: set[FrameKey],
    artifacts: Path,
    *,
    legacy_records: dict[tuple[str, str], dict[str, Any]] | None = None,
    codino: Path | None = None,
) -> BaselineRows:
    key = (model, backend)
    if key in BASELINE_CONDITIONS:
        if legacy_records is None:
            _, legacy_records = legacy_evidence()
        record, root = legacy_records[key], artifacts
    elif key in CODINO_CONDITIONS and codino is not None:
        record, root = _codino_records(codino)[key], codino
    else:
        raise ValueError(f"No pinned baseline input for {model}/{backend}")
    header = prediction_rows.PredictionHeader(
        EVALUATION_ID, EVALUATION_SHA256, model, backend, False
    )
    pin = record["predictions"]
    receipt = json.loads(pinned_file(root, record["accuracy"]).read_bytes())
    if receipt["predictions_sha256"] != pin["sha256"]:
        raise ValueError(
            f"Accuracy receipt and prediction hash disagree for {model}/{backend}"
        )
    if key in CODINO_CONDITIONS and (
        receipt["condition"] != header.as_json()
        or receipt["score_cutoff"] is not None
        or receipt["runtime"]["batch_size"] != 1
        or receipt["score"]["overall"]["detection"]["recall_by_iou"]
        != record["published_recall"]
    ):
        raise ValueError(
            f"Co-DINO receipt disagrees with the pinned condition for {model}"
        )
    return BaselineRows(
        prediction_rows.read_predictions(
            pinned_file(root, pin), header, expected_frames=expected
        ),
        receipt,
        record,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage_codino(args.source, args.output)


if __name__ == "__main__":
    main()
