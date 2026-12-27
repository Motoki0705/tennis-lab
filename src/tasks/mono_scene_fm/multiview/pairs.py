"""Difference of two methods on the three-camera recordings, paired by clip. CPU only.

Each side lists the evaluation directories of one method, one per training seed. A clip
counts with the mean over its cameras, then over the training seeds. The recordings for
training and for validation are never averaged, unless no model was trained on them.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES, interval95
from ..evaluation.metrics import PRIMARY, Metrics
from ..evaluation.report import aggregate
from ..features.inputs import Row
from .data import use_of

SIDES = tuple(f"{side}_{key}" for side in ("near", "far") for key in PRIMARY[1:])


@dataclass(frozen=True)
class Scored:
    name: str
    source: Row  # what must be the same for a comparison
    trained: bool
    clips: dict[str, Metrics]

    @classmethod
    def read(cls, directory: Path) -> Scored:
        """``directory`` is the output of one experiment, with ``--meiji-val``."""
        summary = json_object((directory / "summary.json").read_bytes(), "summary")
        path = directory / "meiji3/seed0.json"
        report, scores = summary["meiji_val"], json_object(path.read_bytes(), "seed0")
        whole, sides = (
            {(r["clip"], r["camera"]): r["metrics"] for r in rows}
            for rows in (scores["examples"], report["sides"]["examples"])
        )
        if whole.keys() != sides.keys():
            raise ValueError(f"{directory}: the two tables cover different views")
        rows = [
            dict(
                clip=clip,
                metrics={k: metrics[k] for k in PRIMARY}
                | {k: sides[clip, camera].get(k) for k in SIDES},
            )
            for (clip, camera), metrics in whole.items()
        ]
        dataset = report["dataset"]
        return cls(
            summary["experiment"],
            dict(
                {k: dataset[f"{k}_sha256"] for k in ("inputs", "skeletons", "teacher")},
                views=sorted(whole),
                body=summary["body_sha256"],
            ),
            bool(report["trained_on"]),
            aggregate(rows)["clips"],
        )


def difference(left: list[Scored], right: list[Scored], use: Callable) -> Row:
    """``left`` minus ``right`` over the clips that ``use`` selects."""
    result: Row = {}
    for key in (*PRIMARY, *SIDES):
        values = [
            {c: m[key] for c, m in run.clips.items() if use(c)} for run in left + right
        ]
        known = [{c for c, v in run.items() if v is not None} for run in values]
        # The teacher alone decides which clips have a score.
        if any(clips != known[0] for clips in known):
            raise ValueError(f"{key}: the runs score different clips")
        clips = sorted(known[0])
        if not clips:
            continue
        table = np.array([[run[c] for c in clips] for run in values])
        a, b = table[: len(left)], table[len(left) :]
        delta = a.mean(0) - b.mean(0)
        result[key] = dict(
            left=float(a.mean()),
            right=float(b.mean()),
            difference=float(delta.mean()),
            ci95=interval95(delta),
            by_seed=[float(x) for x in a.mean(1) - b.mean(1)],
            clips=dict(zip(clips, delta.tolist(), strict=True)),
            clips_without_teacher=sorted(values[0].keys() - known[0]),
        )
    return result


def compare(left: list[Path], right: list[Path]) -> Row:
    """The runs of both sides are in the same order of training seeds."""
    if not left or len(left) != len(right):
        raise ValueError("Expected the same training seeds on both sides")
    a, b = ([Scored.read(path) for path in side] for side in (left, right))
    runs = a + b
    if len({run.name for run in runs}) != len(runs):
        raise ValueError("Expected distinct experiments")
    if any(run.source != runs[0].source for run in runs):
        raise ValueError("Mismatched inputs, teachers, body or views")
    report: Row = dict(
        left=[run.name for run in a],
        right=[run.name for run in b],
        teacher_sha256=runs[0].source["teacher"],
        replicates=REPLICATES,
        seed=BOOTSTRAP_SEED,
        train=difference(a, b, lambda clip: use_of(clip) == "train"),
        val=difference(a, b, lambda clip: use_of(clip) == "val"),
    )
    if not any(run.trained for run in runs):
        report["all"] = difference(a, b, lambda clip: True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, nargs="+", required=True)
    parser.add_argument("--right", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.left, args.right)
    save_json(report, args.output)
    for group in ("val", "train", "all"):
        for key, row in report.get(group, {}).items():
            low, high = row["ci95"]
            print(
                f"{group:5} {key:15} {row['left']:8.3f} {row['right']:8.3f} "
                f"{row['difference']:+.3f} [{low:+.3f}, {high:+.3f}] "
                f"seeds {[round(x, 3) for x in row['by_seed']]} n={len(row['clips'])}"
            )


if __name__ == "__main__":
    main()
