"""Paired comparisons of complete evaluation directories. CPU only."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from ..ball.store import AI_VERSION, BALL_VERSIONS, manifest_sha
from ..features.inputs import Row
from .metrics import DEVELOPMENT

REPLICATES = 10000
BOOTSTRAP_SEED = 42


def interval95(x: np.ndarray) -> list[float]:
    """Percentile interval of the mean over clips. Equal sizes share their draws."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    index = rng.integers(0, len(x), size=(REPLICATES, len(x)))
    bounds = np.asarray(np.quantile(x[index].mean(axis=1), [0.025, 0.975]))
    return [float(q) for q in bounds]


def paired(left: Row, right: Row) -> Row:
    """Both inputs map clip IDs to scores after view averaging."""
    ids = sorted(left)
    if len(ids) != 11 or left.keys() != right.keys():
        raise ValueError("Comparison requires the same 11 clips")
    if any(left[c].keys() != right[c].keys() for c in ids):
        raise ValueError("Comparison requires identical metrics")
    result = {}
    for key in sorted(left[ids[0]]):
        delta = {
            c: None
            if left[c][key] is None or right[c][key] is None
            else left[c][key] - right[c][key]
            for c in ids
        }
        # Never silently change the population of the 11-clip comparison.
        mean = None
        interval = None
        if all(v is not None for v in delta.values()):
            x = np.array(list(delta.values()), dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError("Non-finite paired score")
            mean = float(x.mean())
            interval = interval95(x)
        result[key] = dict(clips=delta, mean=mean, ci95=interval)
    return result


def measures(report: Row) -> Row:
    return {
        clip: {key: score[key] for key in DEVELOPMENT}
        for clip, score in report["overall"]["clips"].items()
    }


def compare(directories: list[Path]) -> Row:
    runs: dict[str, Row] = {}
    sources: Row = {}
    reference = None
    pairs = None
    skeleton = None
    references = []
    for directory in directories:

        def read(name: str, root: Path = directory) -> Row:
            return json_object((root / f"{name}.json").read_bytes(), name)

        summary = read("summary")
        diag = read("diagnostics")
        main = read("seed0")
        baseline = read("constant")
        name = summary["experiment"]
        if name in runs or not summary["result"]["development_only"]:
            raise ValueError("Expected distinct development runs")
        views = sorted(
            (row["clip"], row["camera"], row["frames"]) for row in main["examples"]
        )
        if len(views) != 44 or len(set(views)) != 44:
            raise ValueError("Expected 44 validation views")
        signature = dict(
            inputs=summary["dataset"]["inputs_sha256"],
            teacher=summary["dataset"]["teacher_sha256"],
            body=summary["body_sha256"],
            views=views,
            diagnostic_views={
                k: sorted((r["clip"], r["camera"]) for r in v["examples"])
                for k, v in diag["s0"].items()
            },
        )
        visual = summary["config"].get("visual", True)
        digest = summary["dataset"].get("skeleton_sha256")
        if summary["config"].get("skeleton", False):
            if not digest or (skeleton is not None and skeleton != digest):
                raise ValueError("Mismatched skeleton inputs")
            skeleton = digest
        version = summary["config"].get("ball_version")
        if (
            version != BALL_VERSIONS.get(name)
            or (version is not None and not summary["config"].get("ball_2d"))
            or version != summary["dataset"].get("ball_version")
            or (
                summary["config"].get("ball_2d", False)
                and summary["dataset"].get("ball_sha256") != manifest_sha(version)
            )
        ):
            raise ValueError("Mismatched ball inputs")
        if version == AI_VERSION:
            references.append(name)
        if visual:
            if pairs is not None and pairs != diag["pairs"]:
                raise ValueError("Mismatched replacement pairs")
            pairs = diag["pairs"]
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError("Mismatched inputs, teachers, body or views")
        sources[name] = dict(
            run=summary["source_run"],
            checkpoint=summary["source_sha256"],
            config=summary["config"],
        )
        main_scores = measures(main)
        constant = measures(baseline)
        kinds = ("real", "wrong", "constant") if visual else ("real", "constant")
        runs[name] = dict(
            seed0=main_scores,
            constant=constant,
            **({"wrong": measures(diag["wrong_video"])} if visual else {}),
            **{
                f"s0_{split}_{kind}": data[kind]["clips"]
                for split, data in diag["s0"].items()
                for kind in kinds
            },
        )
    if not runs:
        raise ValueError("No runs to compare")
    comparisons = {}
    for a, b in combinations(sorted(runs), 2):
        comparisons[f"{a} minus {b}"] = {
            key: paired(runs[a][key], runs[b][key])
            for key in runs[a]
            if "constant" not in key and key in runs[b]
        }
    controls = {}
    for name, run in runs.items():
        controls[name] = {
            f"{field} minus {control}": paired(run[field], run[control])
            for field, control in [("seed0", "wrong"), ("seed0", "constant")]
            + [
                (f"s0_{split}_real", f"s0_{split}_{kind}")
                for split in ("train", "val")
                for kind in ("wrong", "constant")
            ]
            if control in run
        }
    return dict(
        development_only=True,
        replicates=REPLICATES,
        seed=BOOTSTRAP_SEED,
        sources=sources,
        **({"reference_only": references} if references else {}),
        comparisons=comparisons,
        controls=controls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    save_json(compare(args.runs), args.output)
