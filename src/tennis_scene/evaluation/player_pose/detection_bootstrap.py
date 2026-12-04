"""Paired cluster bootstrap for recall with a fixed reference cohort."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.tennis_scene.evaluation.player_pose.scoring import IOU_CUTOFFS
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    Mask,
    TemporalReference,
)


@dataclass(frozen=True)
class BootstrapPolicy:
    draws: int
    seed: int
    equivalence_margin_pp: float

    def __post_init__(self) -> None:
        if self.draws < 1 or self.seed < 0 or not 0 < self.equivalence_margin_pp <= 100:
            raise ValueError("Invalid paired bootstrap policy")


def classify_interval(low_pp: float, high_pp: float, margin_pp: float) -> str:
    if not -100 <= low_pp <= high_pp <= 100 or not 0 < margin_pp <= 100:
        raise ValueError("Invalid recall difference interval or equivalence margin")
    if low_pp > 0:
        return "superior"
    if high_pp < 0:
        return "inferior"
    if -margin_pp < low_pp and high_pp < margin_pp:
        return "equivalent"
    return "inconclusive"


def compare_recall(
    cohort: TemporalReference,
    conditions: Mapping[str, Mask],
    baseline_conditions: Collection[str],
    groups: Sequence[str],
    policy: BootstrapPolicy,
) -> dict[str, Any]:
    """Resample the same clip/camera/player clusters for every condition in a stratum."""
    names = sorted(conditions)
    baselines = sorted(set(baseline_conditions))
    shape = (len(cohort.times), len(IOU_CUTOFFS))
    if (
        not baselines
        or not set(baselines) <= conditions.keys()
        or any(
            hits.shape != shape or hits.dtype != np.bool_
            for hits in conditions.values()
        )
    ):
        raise ValueError("Require aligned per-reference hits and at least one baseline")
    hits = np.stack([conditions[name] for name in names], axis=1)
    clusters = [rows for _, rows in sorted(cohort.cluster_rows.items())]
    baseline_indices = [names.index(name) for name in baselines]
    results: dict[str, Any] = {}

    for group in groups:
        mask = cohort.groups[group]
        eligible = [rows[mask[rows]] for rows in clusters]
        eligible = [rows for rows in eligible if len(rows)]
        if not eligible:
            results[group] = {"clusters": 0, "references": 0, "recall_by_iou": None}
            continue
        totals = np.array([len(rows) for rows in eligible], dtype=np.int64)
        successes = np.stack([hits[rows].sum(axis=0) for rows in eligible])
        points = successes.sum(axis=0)
        cluster_count = len(totals)
        generator = np.random.default_rng(policy.seed)
        weights = generator.multinomial(
            cluster_count, np.full(cluster_count, 1 / cluster_count), size=policy.draws
        )
        sampled_totals = weights @ totals
        num_references = int(totals.sum())
        by_iou = {}
        for index, cutoff in enumerate(IOU_CUTOFFS):
            threshold_hits = points[:, index]
            best = max(baseline_indices, key=lambda col: threshold_hits[col])
            # The same baseline choice and cluster draw apply to every condition.
            counts = successes[:, :, index] - successes[:, best, index, None]
            differences = (weights @ counts) / sampled_totals[:, None] * 100
            bounds = np.percentile(differences, [2.5, 97.5], axis=0, method="linear")
            by_iou[f"{cutoff:.2f}"] = {
                "baseline": names[best],
                "conditions": {
                    name: {
                        "difference_pp": int(threshold_hits[col] - threshold_hits[best])
                        / num_references
                        * 100,
                        "interval_95_pp": [
                            float(bounds[0, col]),
                            float(bounds[1, col]),
                        ],
                        "judgement": classify_interval(
                            float(bounds[0, col]),
                            float(bounds[1, col]),
                            policy.equivalence_margin_pp,
                        ),
                    }
                    for col, name in enumerate(names)
                },
            }
        results[group] = {
            "clusters": cluster_count,
            "references": num_references,
            "recall_by_iou": by_iou,
        }
    return {
        "policy": {
            "draws": policy.draws,
            "seed": policy.seed,
            "cluster": ["clip_id", "camera_id", "player_id"],
            "eligible_clusters": "clusters with at least one reference in the stratum",
            "best_baseline": "highest pooled recall per stratum and IoU; tie by ascending condition ID",
            "interval": "paired percentile 95%",
            "equivalence_margin_pp": policy.equivalence_margin_pp,
            "judgement_order": ["superior", "inferior", "equivalent", "inconclusive"],
        },
        "baseline_conditions": baselines,
        "strata": results,
    }
