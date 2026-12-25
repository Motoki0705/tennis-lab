"""Fixed video replacements and endpoint reconstruction on the development split."""

from __future__ import annotations

from pathlib import Path

import torch

from src.utils.io import save_json

from ..features.inputs import Row
from ..inference.euler import generate
from ..models.process import Process
from ..models.state import Scene, Statistics
from ..models.transformer import FeatureGrid, Velocity
from ..training.data import Dataset, Example
from ..training.objective import components
from .body import Body
from .metrics import score
from .report import aggregate, evaluate, stratified


def replacement_pairs(examples: list[Example]) -> dict[str, Example]:
    """Cycle sorted clips within a split. All cameras use the same next clip."""
    rows = {(e.row["clip"], e.row["camera"]): e for e in examples}
    clips = sorted({c for c, _ in rows})
    if (
        len(clips) < 2
        or len(rows) != len(examples)
        or len({e.row["split"] for e in examples}) != 1
    ):
        raise ValueError("Need distinct clips in a single split")
    successor = dict(zip(clips, clips[1:] + clips[:1], strict=True))
    return {e.name: rows[successor[c], camera] for (c, camera), e in rows.items()}


def subset(examples: list[Example], stride: int) -> list[Example]:
    clips = sorted({e.row["clip"] for e in examples})
    wanted = {(c, f"cam{i % 4}") for i, c in enumerate(clips[::stride])}
    selected = [e for e in examples if (e.row["clip"], e.row["camera"]) in wanted]
    if (
        len(selected) != 11
        or len(clips) != 11 * stride
        or len(examples) != 4 * len(clips)
    ):
        raise ValueError("Expected 11 selected clips and four views per clip")
    return selected


def swapped_grid(donor: Example, frames: int, strides: tuple[int, ...]) -> FeatureGrid:
    grids = donor.features if isinstance(donor.features, tuple) else (donor.features,)
    parts = tuple(
        grid.index_select(0, torch.arange((frames + stride - 1) // stride) % len(grid))
        for grid, stride in zip(grids, strides, strict=True)
    )
    return parts[0] if len(parts) == 1 else parts


def endpoint(
    model: Velocity, stats: Statistics, e: Example, features: FeatureGrid
) -> Row:
    """Masked MSE of standardized clean predictions, including the FM reconstruction."""
    if model.training:
        raise ValueError("Endpoint requires eval mode")
    path = Process(model.cfg)
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(0)
    initial = path.initial(e.frames, rng)
    zero = torch.zeros((), device=device)
    with (
        torch.no_grad(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        out = model(
            initial,
            zero,
            model.condition(
                features,
                e.frames,
                e.pose,
                e.ball_2d,
                player_slots=e.player_slots,
            ),
        )
    estimate = path.estimate(initial, out, zero).to(torch.device("cpu"))
    target = stats.to(torch.device("cpu")).normalize(e.target())
    weights, pelvis = e.weights(), e.pelvis_weight()

    def errors(x: Scene) -> Row:
        terms = components(x, target, weights, pelvis=pelvis, split_static=True)
        return {key: float(value) for key, value in terms.items()}

    return dict(
        real=errors(estimate),
        constant=errors(Scene(*(torch.zeros_like(x) for x in target))),
    )


def diagnostics(
    model: Velocity, stats: Statistics, data: Dataset, body: Body, output: Path
) -> Row:
    if model.weight_source != model.cfg.generation_weights:
        raise ValueError("Diagnostics require the configured generation weights")
    result: Row = {"development_only": True, "s0": {}, "pairs": {}}
    for split, examples, stride in (("train", data.train, 4), ("val", data.val, 1)):
        donors = replacement_pairs(examples) if model.cfg.visual else {}
        selected = subset(examples, stride)
        result["pairs"][split] = {
            e.name: donors[e.name].name
            for e in (examples if split == "val" else selected)
            if donors
        }
        rows = []
        for e in selected:
            correct = endpoint(model, stats, e, e.features)
            item = dict(clip=e.row["clip"], camera=e.row["camera"], **correct)
            if donors:
                other = endpoint(
                    model,
                    stats,
                    e,
                    swapped_grid(donors[e.name], e.frames, model.cfg.strides),
                )
                item.update(donor=donors[e.name].name, wrong=other["real"])
            rows.append(item)
        result["s0"][split] = {
            k: aggregate(rows, k) for k in ("real", "constant", "wrong") if k in rows[0]
        }
        result["s0"][split]["examples"] = rows
    if not model.cfg.visual:
        result["wrong_video"] = None
        save_json(result, output / "diagnostics.json")
        return result
    replaced = []
    without_video = []
    donors = replacement_pairs(data.val)
    for e in data.val:
        donor = donors[e.name]
        scene = generate(
            model,
            stats,
            swapped_grid(donor, e.frames, model.cfg.strides),
            e.frames,
            seed=0,
            pose=e.pose,
            ball_2d=e.ball_2d,
            player_slots=e.player_slots,
        )
        row = score(e, body(e.target()), body(scene), development=True)
        replaced.append(dict(**row, donor=donor.name))
        if model.cfg.video_dropout:
            empty = generate(
                model,
                stats,
                None,
                e.frames,
                seed=0,
                pose=e.pose,
                ball_2d=e.ball_2d,
                player_slots=e.player_slots,
            )
            without_video.append(
                score(e, body(e.target()), body(empty), development=True)
            )
    if without_video:
        result["no_video"] = stratified(without_video)
    result["wrong_video"] = stratified(replaced)
    save_json(result, output / "diagnostics.json")
    return result


def evaluate_development(
    model: Velocity, stats: Statistics, data: Dataset, body: Body, output: Path
) -> Row:
    if data.identity["smoke"] or any(e.row["split"] != "train" for e in data.train):
        raise ValueError("Expected full train and validation splits")
    report = evaluate(model, stats, data.val, body, output, development=True)
    diag = diagnostics(model, stats, data, body, output)
    return dict(
        **report,
        development_only=True,
        **(
            {"no_video": diag["no_video"]["overall"]["mean"]}
            if "no_video" in diag
            else {}
        ),
        wrong_video=diag["wrong_video"]["overall"]["mean"]
        if model.cfg.visual
        else None,
        s0={
            split: {
                key: d[key]["mean"] for key in ("real", "wrong", "constant") if key in d
            }
            for split, d in diag["s0"].items()
        },
    )
