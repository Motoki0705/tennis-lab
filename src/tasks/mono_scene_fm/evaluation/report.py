"""Aggregate views within clips before averaging clips. Keep oracle results separate."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.utils.io import save_json

from ..features.inputs import Row
from ..inference.euler import generate_many
from ..models.state import Statistics
from ..models.transformer import Velocity
from ..training.data import Example
from .body import Body
from .metrics import DEVELOPMENT, PRIMARY, RATIOS, Metrics, score


def average(rows: Sequence[Metrics]) -> Metrics:
    result: Metrics = {}
    for key in sorted({k for row in rows for k in row}):
        values = [r[key] for r in rows if r.get(key) is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def aggregate(rows: list[Row], field: str = "metrics") -> Row:
    by_clip: dict[str, list[Metrics]] = defaultdict(list)
    for row in rows:
        if row[field]:
            by_clip[row["clip"]].append(row[field])
    clips = {k: average(v) for k, v in by_clip.items()}
    means = average(list(clips.values()))
    return dict(
        mean=means,
        clips=clips,
        views=sum(map(len, by_clip.values())),
        clips_per_metric={
            k: sum(c.get(k) is not None for c in clips.values()) for k in means
        },
        views_per_metric={
            k: sum(r[field].get(k) is not None for r in rows) for k in means
        },
    )


def stratified(rows: list[Row]) -> Row:
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        f = r["frames"]
        groups[r["camera"]].append(r)
        groups["lt10s" if f < 300 else "10to20s" if f < 600 else "ge20s"].append(r)
    return dict(
        overall=aggregate(rows),
        by_group={k: aggregate(v) for k, v in groups.items()},
        body_camera_matches={
            k: aggregate(rows, k) for k in ("body_match", "body_other")
        },
        examples=rows,
    )


def summarize(
    samples: list[list[Row]],
    baseline: list[Row],
    output: Path,
    *,
    generation_weights: str,
    development: bool = False,
) -> Row:
    if len(samples) != 8 or not baseline:
        raise ValueError("Expected one baseline and eight seeds per example")
    measures = DEVELOPMENT if development else PRIMARY
    by_seed = [aggregate(rows) for rows in samples]
    seeds = [r["mean"] for r in by_seed]
    oracle, spread = [], []
    for ref, *draws in zip(baseline, *samples, strict=True):
        key = {k: ref[k] for k in ("clip", "camera", "frames")}
        if any(any(row[k] != v for k, v in key.items()) for row in draws):
            raise ValueError("Mismatched examples across seeds")
        best: Metrics = {}
        std: Metrics = {}
        indices: dict[str, int | None] = {}
        for metric in measures:
            values = [r["metrics"][metric] for r in draws]
            if all(v is None for v in values) or (
                metric == "pelvis_px" and any(v is None for v in values)
            ):
                std[metric] = None
                if metric not in RATIOS:
                    best[metric] = indices[metric] = None
            elif any(v is None for v in values):
                raise ValueError("Seed-dependent teacher coverage")
            else:
                if metric in RATIOS:
                    # A smaller norm ratio can mean excessive smoothing.
                    std[metric] = float(np.std(values))
                    continue
                indices[metric] = int(np.argmin(values))
                best[metric] = min(values)
                std[metric] = float(np.std(values))
        oracle.append(dict(**key, metrics=best, selected_seed=indices))
        spread.append(dict(**key, metrics=std))

    seed_std = {
        k: float(np.std([s[k] for s in seeds]))
        if all(s[k] is not None for s in seeds)
        else None
        for k in measures
    }
    label = {"development_only": True} if development else {}
    main = dict(
        **label, generation_weights=generation_weights, **stratified(samples[0])
    )
    save_json(main, output / "seed0.json")
    save_json(dict(**label, **stratified(baseline)), output / "constant.json")
    save_json(
        dict(
            **label,
            generation_weights=generation_weights,
            seed_scores=seeds,
            **({"per_seed": by_seed} if development else {}),
            seed_score_std=seed_std,
            per_example_std=aggregate(spread),
            examples=spread,
        ),
        output / "diversity.json",
    )
    save_json(
        dict(
            **label,
            generation_weights=generation_weights,
            per_metric_minimum=aggregate(oracle),
            examples=oracle,
        ),
        output / "best_of_8.json",
    )
    rankings = {}
    for metric in measures:
        if metric in RATIOS:
            continue
        rows = [r for r in samples[0] if r["metrics"][metric] is not None]
        rankings[metric] = [
            {"name": f"{r['clip']}-{r['camera']}", metric: r["metrics"][metric]}
            for r in sorted(rows, key=lambda r: -r["metrics"][metric])
        ]
    save_json(rankings, output / "ranking.json")
    return dict(
        generation_weights=generation_weights,
        seed0=seeds[0],
        constant=aggregate(baseline)["mean"],
    )


def evaluate(
    model: Velocity,
    stats: Statistics,
    val: list[Example],
    body: Body,
    output: Path,
    *,
    development: bool = False,
) -> Row:
    if model.weight_source != model.cfg.generation_weights:
        raise ValueError("Evaluation requires the configured generation weights")
    samples: list[list[Row]] = [[] for _ in range(8)]
    baseline = []
    directory = output / "predictions"
    directory.mkdir(parents=True)
    for e in val:
        if e.row["split"] != "val":
            raise ValueError("Validation examples only")
        target = body(e.target())
        baseline.append(
            score(e, target, body(stats.constant(e.frames)), development=development)
        )
        draws = generate_many(
            model,
            stats,
            e.loaded().features,
            e.frames,
            range(8),
            pose=e.pose,
            ball_2d=e.ball_2d,
            player_slots=e.player_slots,
        )
        for seed, scene in enumerate(draws):
            samples[seed].append(score(e, target, body(scene), development=development))
            if seed == 0:
                np.savez(directory / f"{e.name}.npz", **scene.arrays())
        print(e.name, samples[0][-1]["metrics"], flush=True)
    return summarize(
        samples,
        baseline,
        output,
        generation_weights=model.weight_source,
        development=development,
    )
