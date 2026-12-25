"""Apply the E005 acceptance rule that was fixed before the results; exit 3 when it fails.

Every seed is compared with the deployed model. It passes when the court step of scene
reconstruction places the court correctly in more images, accepts no more wrong courts,
and the median error on broadcast images is at most 0.3 px higher.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from adopt import ALLOWED_BROADCAST_PX, broadcast_median

BLOCK = 4  # of the 24 scored clips, as wide as 12 of all 69 in compare.py


def read(pipeline: Path, raw: Path) -> dict[str, Any]:
    """Join the two score files of one model and refuse files of different models."""
    data = json.loads(pipeline.read_text())
    if data["checkpoint_sha256"] != json.loads(raw.read_text())["checkpoint_sha256"]:
        raise ValueError(f"{pipeline.name} and {raw.name} score different weights.")
    rows = {(row["clip"], row["camera"]): row for row in data["rows"]}
    if len(rows) != len(data["rows"]):
        raise ValueError(f"{pipeline.name} scores an image twice.")
    return {
        "sha256": data["checkpoint_sha256"],
        "correct": {key: bool(row["h_ok"]) for key, row in rows.items()},
        "wrong": sum(r["h_px"] is not None and not r["h_ok"] for r in rows.values()),
        "broadcast": broadcast_median(raw),
    }


def passes(baseline: dict[str, Any], candidate: dict[str, Any]) -> bool:
    return (
        sum(candidate["correct"].values()) > sum(baseline["correct"].values())
        and candidate["wrong"] <= baseline["wrong"]
        and candidate["broadcast"] - baseline["broadcast"] <= ALLOWED_BROADCAST_PX
    )


def interval(difference: np.ndarray) -> tuple[float, float]:
    """Resample runs of neighbouring clips; it covers the choice of clips only."""
    clips = len(difference)
    rng = np.random.default_rng(0)
    starts = rng.integers(clips, size=(4000, -(-clips // BLOCK)))
    picks = ((starts[..., None] + np.arange(BLOCK)) % clips).reshape(4000, -1)
    low, high = np.percentile(difference[picks[:, :clips]].sum(axis=1), [2.5, 97.5])
    return float(low), float(high)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    files = {"nargs": 2, "type": Path, "metavar": ("PIPELINE", "RAW")}
    parser.add_argument("--baseline", required=True, **files)
    parser.add_argument("--candidate", required=True, action="append", **files)
    args = parser.parse_args()
    baseline = read(*args.baseline)
    candidates = [read(*pair) for pair in args.candidate]
    models = {model["sha256"] for model in (baseline, *candidates)}
    if len(models) != 3:
        raise ValueError("The rule needs the deployed model and two different seeds.")
    keys = sorted(baseline["correct"])
    clips, cameras = (sorted({key[i] for key in keys}) for i in (0, 1))
    if len(keys) != len(clips) * len(cameras):
        raise ValueError("Every clip needs one image of every camera.")
    results = []
    for model, (pipeline, _) in zip(
        (baseline, *candidates), (args.baseline, *args.candidate), strict=True
    ):
        if sorted(model["correct"]) != keys:
            raise ValueError("The files do not score the same images.")
        table = np.array([[model["correct"][c, v] for v in cameras] for c in clips])
        counts = " ".join(f"{v}={n}" for v, n in zip(cameras, table.sum(0), strict=True))
        print(
            f"{pipeline.stem}: correct {table.sum()}/{table.size} ({counts}), "
            f"wrong {model['wrong']}, broadcast {model['broadcast']:.2f} px"
        )
        results.append(table.astype(int))
    for model, table, (pipeline, _) in zip(
        candidates, results[1:], args.candidate, strict=True
    ):
        change = table - results[0]
        low, high = interval(change.sum(axis=1))
        print(
            f"{pipeline.stem}: {change.sum():+d} images [{low:+.0f}, {high:+.0f}] over clips, "
            f"gained {(change > 0).sum()}, lost {(change < 0).sum()}, "
            f"broadcast {model['broadcast'] - baseline['broadcast']:+.2f} px, "
            f"{'pass' if passes(baseline, model) else 'FAIL'}"
        )
    accepted = all(passes(baseline, model) for model in candidates)
    print("accepted" if accepted else "not accepted")
    return 0 if accepted else 3


if __name__ == "__main__":
    raise SystemExit(main())
