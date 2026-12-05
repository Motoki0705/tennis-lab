"""Audit score selection and source-frame alignment in the saved PT16 output."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from baseline_inputs import _codino_records
from protocol import COMMON_SCORE, EVALUATION_SHA256, SOURCE_ID, SOURCE_SHA256

from src.tennis_scene.evaluation.player_pose.bundle import (
    load_reference_frames,
    pinned_file,
)
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, ReferenceFrame
from src.utils.checksum import dual_sha256
from src.utils.geometry.bbox import match_iou, pairwise_iou
from src.utils.io import write_json_atomic

STANDARD = ("taq-pt16-stride1", "memotr-pt16-stride1")
CONTROL = "codino-vit-l/pt16"
OFFSETS = (-15, -5, -2, -1, 0, 1, 2, 5, 15)


def key_of(row: Mapping[str, Any]) -> FrameKey:
    return FrameKey(row["clip_id"], row["camera_id"], row["source_frame"])


def frame_counts(
    reference: ReferenceFrame, row: Mapping[str, Any], birth: float | None
) -> Counter[str]:
    boxes = np.asarray(row["boxes_xyxy"], dtype=float).reshape(-1, 4)
    scores = np.asarray(row["scores"], dtype=float)
    if scores.shape != (len(boxes),) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and aligned with decoder boxes")
    overlaps = pairwise_iou(reference.boxes_xyxy, boxes)
    if not np.isfinite(overlaps).all():
        raise ValueError("Decoder coordinates must be finite")
    above = overlaps >= 0.50
    result = Counter(
        references=len(reference.player_ids),
        query_rows=len(scores),
        lower_score_query_rows=int((scores < COMMON_SCORE).sum()),
        references_with_localized_query=int(above.any(axis=1).sum()),
        references_with_only_low_score_query=int(
            (above.any(axis=1) & ~above[:, scores >= COMMON_SCORE].any(axis=1)).sum()
        ),
    )
    for name, floor in (
        ("unfiltered", None),
        ("official", birth),
        ("common", COMMON_SCORE),
    ):
        selected = overlaps if floor is None else overlaps[:, scores >= floor]
        for cutoff in (0.50, 0.75):
            result[f"{name}_{cutoff:.2f}"] = len(match_iou(selected, cutoff)[0])
    return result


def collect_scoring(
    path: Path,
    reference: Mapping[FrameKey, ReferenceFrame],
    *,
    birth: float | None,
) -> dict[str, dict[str, Any]]:
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    heights: dict[str, list[float]] = defaultdict(list)
    worst_frames: dict[str, tuple[int, int, int]] = {}
    seen = set()
    with path.open("rb") as source:
        header = json.loads(next(source))
        if (
            header["manifest_sha256"] != EVALUATION_SHA256
            or header["schema"] != "player_model_predictions_v1"
        ):
            raise ValueError(f"Unexpected prediction header at {path}")
        for line in source:
            row = json.loads(line)
            key = key_of(row)
            if key in seen or key not in reference:
                raise ValueError(f"Unexpected scoring frame {key} in {path}")
            seen.add(key)
            frame = reference[key]
            series = f"{key.clip_id}/{key.camera_id}"
            counts = frame_counts(frame, row, birth)
            totals[series].update(counts)
            heights[series].extend(
                (frame.boxes_xyxy[:, 3] - frame.boxes_xyxy[:, 1]).tolist()
            )
            misses = counts["references"] - counts["common_0.50"]
            if key.source_frame >= 3:
                choice = (misses, counts["references"], -key.source_frame)
                worst_frames[series] = max(worst_frames.get(series, choice), choice)
    if seen != reference.keys():
        raise ValueError(f"Incomplete scoring frame set at {path}")
    return {
        series: {
            **counts,
            "median_reference_height_px": float(np.median(heights[series])),
            "review_frame": -worst_frames[series][2],
        }
        for series, counts in sorted(totals.items())
    }


def shifts(
    case: Path,
    receipt: Mapping[str, Any],
    reference: Mapping[FrameKey, ReferenceFrame],
    selected: set[str],
    birth: float,
) -> dict[str, dict[str, Any]]:
    frame_count = {
        f"{row['clip_id']}/{row['camera_id']}": row["emitted_frames"]
        for row in receipt["series"]
    }
    rows: dict[str, dict[int, dict[str, Any]]] = {series: {} for series in selected}
    prefixes = tuple(
        (
            json.dumps({"clip_id": clip, "camera_id": camera}, separators=(",", ":"))[
                :-1
            ]
            + ","
        ).encode()
        for clip, camera in (series.rsplit("/", 1) for series in sorted(selected))
    )
    with pinned_file(case, receipt["rows"]).open("rb") as source:
        for line in source:
            if not line.startswith(prefixes):
                continue
            row = json.loads(line)
            key = key_of(row)
            series = f"{key.clip_id}/{key.camera_id}"
            if (
                row["last_consumed_frame"] != key.source_frame
                or row["unavailable_reason"] is not None
                or row["scoring_frame"] != (key in reference)
                or key.source_frame in rows[series]
            ):
                raise ValueError(f"Invalid native chronology at {key}")
            rows[series][key.source_frame] = row["raw"]
    result = {}
    for series, predictions in sorted(rows.items()):
        if list(predictions) != list(range(frame_count[series])):
            raise ValueError(f"Missing or disordered native rows for {series}")
        eligible = [
            key
            for key in reference
            if f"{key.clip_id}/{key.camera_id}" == series
            and -min(OFFSETS) <= key.source_frame < frame_count[series] - max(OFFSETS)
        ]
        by_offset = {}
        for offset in OFFSETS:
            totals: Counter[str] = Counter()
            for key in eligible:
                totals.update(
                    frame_counts(
                        reference[key], predictions[key.source_frame + offset], birth
                    )
                )
            by_offset[str(offset)] = dict(totals)
        result[series] = by_offset
    return result


def audit(args: argparse.Namespace) -> dict[str, Any]:
    reference = load_reference_frames(args.cohort, expected_sha256=EVALUATION_SHA256)
    model, backend = CONTROL.split("/")
    control_pin = _codino_records(args.codino)[model, backend]["predictions"]
    control = collect_scoring(
        pinned_file(args.codino, control_pin), reference, birth=None
    )
    input_plan = json.loads(args.input_plan.read_bytes())
    if input_plan["source"] != {"id": SOURCE_ID, "manifest_sha256": SOURCE_SHA256}:
        raise ValueError("Unexpected source manifest in archived input plan")
    cases = {}
    for condition in STANDARD:
        root = args.production / "accuracy" / condition
        sequence = root / "sequence"
        receipt_path = sequence / "receipt.json"
        receipt_sha256 = dual_sha256(receipt_path)
        receipt = json.loads(receipt_path.read_bytes())
        scored = json.loads((root / "accuracy.json").read_bytes())
        input_series = input_plan["series"]
        if (
            receipt["input"] != input_plan
            or receipt["settings"]["condition"] != condition
            or scored["sequence_receipt_sha256"] != receipt_sha256
            or len(input_series) != 24
            or any(
                row["reset"] is not True
                or row["clip_id"] != plan["clip_id"]
                or row["camera_id"] != plan["camera_id"]
                or row["emitted_frames"] != len(plan["requested_source_frames"])
                or row["observed_max_lookahead_source_frames"] != 0
                or row["unavailable_frames"]
                for row, plan in zip(receipt["series"], input_series, strict=True)
            )
        ):
            raise ValueError(
                f"Unexpected inputs, series resets or scoring receipt for {condition}"
            )
        birth = scored["official_thresholds"]["birth"]
        raw = pinned_file(sequence, receipt["outputs"]["raw"])
        by_series = collect_scoring(raw, reference, birth=birth)
        for label, mode in (("official", "official"), ("common", "score_ge_0_50")):
            expected = scored["diagnostics"]["raw"][mode]["spatial"]["overall"][
                "detection"
            ]
            for cutoff, recall in expected["recall_by_iou"].items():
                hits = sum(row[f"{label}_{cutoff}"] for row in by_series.values())
                if hits != round(recall * expected["references"]):
                    raise ValueError(
                        f"Archived recall disagrees with decoded projections for {condition}/{label}/{cutoff}"
                    )
        ordered = sorted(
            by_series,
            key=lambda k: by_series[k]["official_0.50"] / by_series[k]["references"],
        )
        cases[condition] = {
            "receipt_sha256": receipt_sha256,
            "raw": receipt["outputs"]["raw"],
            "sidecar": receipt["rows"],
            "settings": receipt["settings"]["detector"],
            "by_series": by_series,
            "all_query_archive_contains_scores_below_common": any(
                row["lower_score_query_rows"] for row in by_series.values()
            ),
            "shift_cases": shifts(
                sequence, receipt, reference, {ordered[0], ordered[-1]}, birth
            ),
        }
    return {
        "schema": "meiji_temporal_low_recall_audit_v1",
        "analysis_sha256": dual_sha256(Path(__file__)),
        "input_plan_sha256": dual_sha256(args.input_plan),
        "evaluation_manifest_sha256": EVALUATION_SHA256,
        "score_cutoffs": {"common": COMMON_SCORE, "spatial_match_iou": [0.5, 0.75]},
        "shift_definition": "prediction source frame minus reference source frame; fixed interior denominator",
        "control": {"id": CONTROL, "predictions": control_pin, "by_series": control},
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "codino", "input-plan", "production", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json_atomic(args.output, audit(args))


if __name__ == "__main__":
    main()
