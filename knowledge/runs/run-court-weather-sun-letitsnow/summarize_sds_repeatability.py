"""Compare memory strategies with the observed rerun spread of the SDS gradient."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import torch

BASELINES = ("baseline-1", "baseline-2", "baseline-3")
CANDIDATES = {
    "stripes-32": "stripes_32",
    "cudnn-layout": "cudnn_layout_first_down_block",
}
DETERMINISTIC = ("deterministic-1", "deterministic-2")


def relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    # Use the larger of the two ordered relative errors for every comparison.
    denominator = min(a.norm().item(), b.norm().item())
    if denominator <= 0:
        raise ValueError("The norm of an SDS sample must be positive")
    return float((a - b).norm().item() / denominator)


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if (
        a["latent"].shape != b["latent"].shape
        or a["gradient"].shape != b["gradient"].shape
    ):
        raise ValueError("SDS tensors must refer to the same dimensions")
    a_grad, b_grad = (row["gradient"].double().flatten() for row in (a, b))
    gradient_l2 = relative_l2(a_grad, b_grad)
    cosine = 1.0
    if gradient_l2 > 0:
        cosine = float(
            torch.nn.functional.cosine_similarity(a_grad, b_grad, dim=0)
            .clamp(-1, 1)
            .item()
        )
    return {
        "pair": [row["report"]["label"] for row in (a, b)],
        "latent_relative_l2": relative_l2(a["latent"].double(), b["latent"].double()),
        "gradient_relative_l2": gradient_l2,
        "gradient_cosine": cosine,
        "latent_bitwise_equal": torch.equal(
            a["latent"].contiguous().view(torch.uint8),
            b["latent"].contiguous().view(torch.uint8),
        ),
        "gradient_bitwise_equal": torch.equal(
            a["gradient"].contiguous().view(torch.uint8),
            b["gradient"].contiguous().view(torch.uint8),
        ),
    }


def worst(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "latent_relative_l2_max": max(row["latent_relative_l2"] for row in rows),
        "gradient_relative_l2_max": max(row["gradient_relative_l2"] for row in rows),
        "gradient_cosine_min": min(row["gradient_cosine"] for row in rows),
    }


def within_rerun_spread(
    candidate: dict[str, float], baseline: dict[str, float]
) -> bool:
    return (
        candidate["gradient_relative_l2_max"] <= baseline["gradient_relative_l2_max"]
        and candidate["gradient_cosine_min"] >= baseline["gradient_cosine_min"]
    )


def summarize(directory: Path) -> dict[str, Any]:
    expected_strategies = (
        dict.fromkeys((*BASELINES, *DETERMINISTIC), "baseline") | CANDIDATES
    )
    trials = {
        label: torch.load(
            directory / f"{label}.pth", weights_only=True, map_location="cpu"
        )
        for label in expected_strategies
    }
    reference = trials[BASELINES[0]]["report"]
    for label, sample in trials.items():
        report = sample["report"]
        deterministic = label in DETERMINISTIC
        if (
            report["label"] != label
            or report["inputs"] != reference["inputs"]
            or report["strategy"] != expected_strategies[label]
            or report["deterministic"] != deterministic
            or report["cublas_workspace_config"]
            != (":4096:8" if deterministic else None)
        ):
            raise ValueError(f"SDS trial {label} does not match the fixed measurement")
        if deterministic and report["status"] == "determinism_unavailable":
            continue
        if (
            report["status"] != "ok"
            or report["noise_sha256"] != reference["noise_sha256"]
            or report["timestep"] != reference["timestep"]
        ):
            raise ValueError(
                f"SDS trial {label} did not record the same noise and timestep"
            )

    baseline_pairs = [
        compare(trials[a], trials[b]) for a, b in combinations(BASELINES, 2)
    ]
    baseline_worst = worst(baseline_pairs)
    alternatives = {}
    for label in CANDIDATES:
        pairs = [compare(trials[base], trials[label]) for base in BASELINES]
        observed = worst(pairs)
        alternatives[label] = {
            "pairs": pairs,
            "worst": observed,
            "within_rerun_spread": within_rerun_spread(observed, baseline_worst),
        }
    strict_trials = [trials[label] for label in DETERMINISTIC]
    strict_pair = (
        compare(*strict_trials)
        if all(sample["report"]["status"] == "ok" for sample in strict_trials)
        else None
    )
    return {
        "trials": {label: sample["report"] for label, sample in trials.items()},
        "baseline_pairs": baseline_pairs,
        "baseline_worst": baseline_worst,
        "alternatives": alternatives,
        "deterministic_pair": strict_pair,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trial_directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
