"""Compare T2 match_default links against the independently derived tracking GT."""

from __future__ import annotations

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS, V4_MANIFEST_SHA256
from src.tennis_scene.player_identity.meiji_benchmark import IDENTITY_SCOPE
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.tennis_scene.player_identity.tracking_sidecars import (
    annotation_tracking_pins,
    input_tracking_pins,
    read_auto_link_inputs,
    read_reviewed_annotation,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_STATUSES,
    PlayerIdentityRow,
    validate_player_identity_rows,
)
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json

METRICS_SHA256 = "a9ce49ea711cd4a13c8723feda1d35570847e882e38cb6ab0ab2ae24709a324c"
ABLATION_SHA256 = "6d06aff606df40588aa4ea0c71adff13565e2ef5b24b0c608606e7733ac1b666"


def compare_link_rows(
    gt: dict[str, list[PlayerIdentityRow]],
    auto: dict[str, list[PlayerIdentityRow]],
) -> dict[str, Any]:
    """Score one inventory with a single permutation and cross-clip pure-track pairs."""
    if gt.keys() != auto.keys():
        raise ValueError("GT and auto-link clip inventories differ")

    gt_status: Counter[str] = Counter()
    auto_status: Counter[str] = Counter()
    table: Counter[tuple[str, str]] = Counter()
    nodes: list[tuple[str, str, str | None]] = []
    matches: Counter[tuple[str, str]] = Counter()
    for clip, gt_rows in gt.items():
        rows = auto[clip]
        if [row["player_track_id"] for row in gt_rows] != [
            row["player_track_id"] for row in rows
        ]:
            raise ValueError(f"{clip}: GT and auto-link P axes differ")
        for truth, prediction in zip(gt_rows, rows, strict=True):
            gt_status[truth["status"]] += 1
            auto_status[prediction["status"]] += 1
            table[truth["status"], prediction["status"]] += 1
            if truth["status"] == "accepted":
                gid = truth["global_player_id"]
                assert gid is not None
                predicted = prediction["global_player_id"]
                nodes.append((clip, gid, predicted))
                if predicted is not None:
                    matches[gid, predicted] += 1

    truth_ids = sorted({gid for gid, _ in matches})
    auto_ids = sorted({gid for _, gid in matches})
    votes = np.array([[matches[gid, pred] for pred in auto_ids] for gid in truth_ids])
    scope_map = {}
    correct = 0
    if votes.size:
        x, y = linear_sum_assignment(votes, maximize=True)
        scope_map = {
            auto_ids[j]: truth_ids[i]
            for i, j in zip(x, y, strict=True)
            if votes[i, j] > 0
        }
        correct = int(votes[x, y].sum())
    scored = sum(matches.values())

    tp = fp = fn = 0
    for (clip_a, gt_a, auto_a), (clip_b, gt_b, auto_b) in combinations(nodes, 2):
        if clip_a == clip_b:
            continue
        actual = gt_a == gt_b
        linked = auto_a is not None and auto_a == auto_b
        tp += actual and linked
        fp += not actual and linked
        fn += actual and not linked

    return {
        "gt_status": {status: gt_status[status] for status in PLAYER_IDENTITY_STATUSES},
        "auto_status": {
            status: auto_status[status] for status in PLAYER_IDENTITY_STATUSES
        },
        "gt_by_auto_status": {
            gt_key: {
                auto_key: table[gt_key, auto_key]
                for auto_key in PLAYER_IDENTITY_STATUSES
            }
            for gt_key in PLAYER_IDENTITY_STATUSES
        },
        "auto_id_to_gt_id": scope_map,
        "correct_accepted_links": correct,
        "accepted_links_with_accepted_gt": scored,
        "accepted_gt_tracks": len(nodes),
        "accepted_link_accuracy": correct / scored if scored else None,
        "accepted_gt_coverage": scored / len(nodes) if nodes else None,
        "pair_tp": tp,
        "pair_fp": fp,
        "pair_fn": fn,
        "pair_precision_denominator": tp + fp,
        "pair_recall_denominator": tp + fn,
        "pair_f1_denominator": 2 * tp + fp + fn,
        "pair_precision": tp / (tp + fp) if tp + fp else None,
        "pair_recall": tp / (tp + fn) if tp + fn else None,
        "pair_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def compare_tracking_sidecars(
    annotation: Path,
    auto: PlayerIdentitySidecars,
    inputs_path: Path,
    historical_run: Path,
    *,
    annotation_sha256: str,
    visual_review_sha256: str,
) -> dict[str, Any]:
    """Report all-clip accuracy and the archived #2746 split metrics."""
    gt_document = read_reviewed_annotation(
        annotation, annotation_sha256, visual_review_sha256=visual_review_sha256
    )
    inputs = read_auto_link_inputs(inputs_path, auto)
    tracking_sha256 = gt_document["tracking_sha256"]
    if (
        auto.links["identity_scope"] != IDENTITY_SCOPE
        or inputs["tracking_sha256"] != tracking_sha256
        or inputs["annotation_file_sha256"] != annotation_sha256
        or inputs["visual_review_sha256"] != visual_review_sha256
        or inputs["review_bundle_sha256"] != gt_document["review_bundle_sha256"]
        or input_tracking_pins(inputs) != annotation_tracking_pins(gt_document)
    ):
        raise ValueError(
            "Expected annotation and auto-link documents for the same T2 input"
        )
    gt = {}
    registry = gt_document["registry_ids"]
    for clip in gt_document["clips"].values():
        clip_id = clip["clip_id"]
        if clip_id in gt:
            raise ValueError(f"Repeated annotation clip: {clip_id}")
        gt[clip_id] = validate_player_identity_rows(
            clip["per_player"], registry, location=clip_id, frames=clip["num_frames"]
        )
    if set(gt) != set(CLIP_IDS):
        raise ValueError("Tracking comparison requires the fixed 69 clips")

    historical = read_pinned_json(historical_run / "metrics.json", METRICS_SHA256)
    ablation = historical_run / "ablation_summary.csv"
    if (
        historical["benchmark_manifest_sha256"] != V4_MANIFEST_SHA256
        or dual_sha256(ablation) != ABLATION_SHA256
    ):
        raise ValueError("Archived #2746 evaluation pins disagree")
    with ablation.open(newline="") as handle:
        baselines = {
            row["split"]: row
            for row in csv.DictReader(handle)
            if row["method"] == "E7_swap_margin"
        }
    split_comparison = {}
    for split in ("dev", "test"):
        clips = [
            f"video_000/{name}" for name in historical["split"][f"{split}_clip_names"]
        ]
        baseline = baselines[split]
        current = compare_link_rows(
            {clip: gt[clip] for clip in clips},
            {clip: auto.per_clip[clip] for clip in clips},
        )
        historical_metrics = {
            "pure_gt_tracks": int(baseline["total_nodes"]),
            "accepted_links_on_pure_gt": int(baseline["accepted_nodes"]),
            **{f"pair_{name}": int(baseline[f"{name}_pairs"]) for name in ("tp", "fp", "fn")},
            **{
                key: float(baseline[key])
                for key in ("pair_precision", "pair_recall", "pair_f1")
            },
        }
        split_comparison[split] = {
            "t2": current,
            "v5_e7_swap_margin": historical_metrics,
            "delta": {
                key: current[key] - historical_metrics[key]
                if current[key] is not None
                else None
                for key in ("pair_precision", "pair_recall", "pair_f1")
            },
        }
    return {
        "schema_version": 1,
        "tracking_sha256": tracking_sha256,
        "visual_review_sha256": visual_review_sha256,
        "review_bundle_sha256": gt_document["review_bundle_sha256"],
        "all_clips": compare_link_rows(gt, auto.per_clip),
        "historical_comparison": {
            "notes": (
                "T2 metrics use the output of a single chronological match_default run with "
                "the i2363 detection-box cache and automatic warm-up. The #2746 E7 values "
                "use keypoint crops and independent partitions initialized from clip_002. "
                "Pair metrics score only tracks with accepted GT."
            ),
            "v5_ablation_sha256": ABLATION_SHA256,
            "splits": split_comparison,
        },
    }
