"""Apply the E005 acceptance rule that was fixed before the results; exit 3 when it fails.

Every seed is compared with the deployed model. It passes when the court step of scene
reconstruction places the court correctly in more images, accepts no more wrong courts,
and the median error on broadcast images is at most 0.3 px higher. Files that do not
follow the fixed conditions are refused, so that they cannot be judged by mistake.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from adopt import ALLOWED_BROADCAST_PX
from report import errors
from train import BASES

MODELS = ("b863", "s42", "s43")
CLIPS, CAMERAS = 24, 4
BLOCK = 4  # clips, as wide as 12 of all 69 in compare.py


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def code_version(queue: Path, run_id: str) -> str:
    """Return the commit that a queued job ran from, if nothing was changed in it."""
    run = json.loads((queue / "repro" / run_id / "run.json").read_text())
    require(run["patch_bytes"] == 0, f"{run_id} ran from changed files.")
    return str(run["commit"])


def read(name: str, scores: Path, campaign: Path, queue: Path) -> dict[str, Any]:
    raw = json.loads((scores / f"e005-{name}.json").read_text())
    pipeline = json.loads((scores / f"e005-pipeline-{name}.json").read_text())
    sha256 = BASES["deployed"].sha256
    if name != "b863":
        run = json.loads((campaign / "runs" / f"e005-far-{name}.json").read_text())
        agreed = {"base": "deployed", "seed": int(name[1:]), "updates": 3000,
                  "subset": f"far-4000-{name}"}  # fmt: skip
        require(agreed.items() <= run.items(), f"{name} was not trained as agreed.")
        sha256 = run["checkpoint_sha256"]
    for file in (raw, pipeline):
        require(file["checkpoint_sha256"] == sha256, f"{name}: other weights scored.")
    require(raw["limit"] is None, f"{name}: not all broadcast images are scored.")
    broadcast = raw["sets"]["tcd-val"]
    rows = {(row["clip"], row["camera"]): row for row in pipeline["rows"]}
    require(len(rows) == len(pipeline["rows"]), f"{name}: an image is scored twice.")
    return {
        "rows": rows,
        "wrong": sum(r["h_px"] is not None and not r["h_ok"] for r in rows.values()),
        "broadcast": float(np.median(errors(broadcast))),
        "points": {r["id"]: [e is not None for e in r["kp"]] for r in broadcast},
        "commits": {code_version(queue, f["queue_run_id"]) for f in (raw, pipeline)},
    }


def same_conditions(models: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Refuse models scored on other images, points or code; return clips and cameras."""
    first = models[0]
    clips, cameras = (sorted({key[i] for key in first["rows"]}) for i in (0, 1))
    require(
        (len(clips), len(cameras)) == (CLIPS, CAMERAS)
        and len(first["rows"]) == CLIPS * CAMERAS,
        "The rule needs one image of 4 cameras in each of 24 clips.",
    )
    for model in models:
        require(model["rows"].keys() == first["rows"].keys(), "Other Meiji images.")
        require(model["points"] == first["points"], "Other broadcast images or points.")
    require(len(set.union(*(m["commits"] for m in models))) == 1, "Other scoring code.")
    return clips, cameras


def passes(baseline: dict[str, Any], candidate: dict[str, Any]) -> bool:
    correct = [sum(r["h_ok"] for r in m["rows"].values()) for m in (baseline, candidate)]
    return (
        correct[1] > correct[0]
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
    for name in ("scores", "campaign", "queue"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    models = [read(name, args.scores, args.campaign, args.queue) for name in MODELS]
    clips, cameras = same_conditions(models)
    tables = [
        np.array([[int(m["rows"][c, v]["h_ok"]) for v in cameras] for c in clips])
        for m in models
    ]
    for name, model, table in zip(MODELS, models, tables, strict=True):
        counts = " ".join(f"{v}={n}" for v, n in zip(cameras, table.sum(0), strict=True))
        print(
            f"{name}: correct {table.sum()}/{table.size} ({counts}), "
            f"wrong {model['wrong']}, broadcast {model['broadcast']:.2f} px"
        )
    for name, model, table in zip(MODELS[1:], models[1:], tables[1:], strict=True):
        change = table - tables[0]
        low, high = interval(change.sum(axis=1))
        print(
            f"{name}: {change.sum():+d} images [{low:+.0f}, {high:+.0f}] over clips, "
            f"gained {(change > 0).sum()}, lost {(change < 0).sum()}, "
            f"broadcast {model['broadcast'] - models[0]['broadcast']:+.2f} px, "
            f"{'pass' if passes(models[0], model) else 'FAIL'}"
        )
    accepted = all(passes(models[0], model) for model in models[1:])
    print("accepted" if accepted else "not accepted")
    return 0 if accepted else 3


if __name__ == "__main__":
    raise SystemExit(main())
