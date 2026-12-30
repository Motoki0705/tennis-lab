"""The values of the conditions D and E, from the training clips and the rules of E036.

The rules are in ``knowledge/research/4891-qwen4-fm/experiments/E036-values.md`` and were
committed before anything here was measured. Each ``choose`` function is one of them.
``main`` writes what was measured (``contacts.csv``, ``flights.csv``, ``differences.npz``)
and ``values.json`` with every value, what it was before, and the numbers behind it.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, product
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from numpy.typing import NDArray
from scipy.special import erf

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..selfcorrect.config import CONDITIONS, EventSettings, load
from ..selfcorrect.contacts import KINDS, heat_map
from .measure import (
    Clip,
    Mask,
    Vector,
    contact_rows,
    differences,
    flight_rows,
    places,
    views,
    with_values,
)
from .measure import read as read_clip
from .native import Native
from .sources import FPS
from .table import read as read_table

PERCENTILES = (1, 5, 50, 95, 99)
SIGMAS = (0.04, 0.05, 0.06)
HALF_HIGH = math.sqrt(2 * math.log(2))  # of a Gaussian, in sigmas: 1.18
GAPS = (0.0, 0.017, 0.034)
WINDOWS = (0.10, 0.135, 0.17, 0.20, 0.25)
CLEARS = (0.017, 0.034, 0.05, 0.067)
# Before ``clear`` is chosen. The fits of whole flights leave out as much at both ends.
ENDS = 0.034
FAR = 0.1  # seconds from a contact: there it bends nothing any more
RADIUS = 0.033
ENOUGH = 30


def describe(x: Vector) -> Row:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    points = [float(np.percentile(x, p)) for p in PERCENTILES]
    return dict(n=len(x), mean=float(x.mean()), sd=float(x.std())) | {
        f"p{p}": v for p, v in zip(PERCENTILES, points, strict=True)
    }


def digits(x: float, count: int = 2) -> float:
    return float(f"{x:.{count}g}")


def outward(low: float, high: float, step: float) -> tuple[float, float]:
    return (
        round(math.floor(low / step + 1e-9) * step, 6),
        round(math.ceil(high / step - 1e-9) * step, 6),
    )


def between(rows: pd.DataFrame, column: str, draws: int = 10_000) -> list[float]:
    """95% interval of the difference of two medians, hard minus soft, over clips."""
    rng = np.random.default_rng(4891)
    medians = []
    for ball in ("hard", "soft"):
        own = rows[(rows.ball == ball) & rows[column].notna()]
        groups = [g[column].to_numpy() for _, g in own.groupby("clip")]
        picks = rng.integers(len(groups), size=(draws, len(groups)))
        medians.append(
            np.array([np.median(np.concatenate([groups[i] for i in p])) for p in picks])
        )
    apart = medians[0] - medians[1]
    return [float(np.percentile(apart, p)) for p in (2.5, 97.5)]


def per_ball(rows: pd.DataFrame, value: Callable[[pd.DataFrame], object]) -> Row:
    """What the value would be if soft and hard balls had their own."""
    return {str(ball): value(own) for ball, own in rows.groupby("ball")}


def rebounds(fast: pd.DataFrame) -> tuple[float, float]:
    return outward(float(fast.up.quantile(0.05)), float(fast.up.quantile(0.95)), 0.05)


def turning(fast: pd.DataFrame) -> pd.Series:
    """How far a bounce is from the usual one, in m/s."""
    return fast.vz_after + fast.up.median() * fast.vz_before


# Condition D


def choose_sigma(errors: Vector) -> tuple[float, float]:
    """``errors``: one standard deviation in seconds for each contact."""
    low, high = 0.0, 1.0
    for _ in range(60):
        at = (low + high) / 2
        within = float(erf(at / (np.maximum(errors, 1e-9) * math.sqrt(2))).mean())
        low, high = (at, high) if within < 0.95 else (low, at)
    fits = [s for s in SIGMAS if HALF_HIGH * s > high]
    if not fits:
        raise ValueError(f"The contacts are {high:.3f} s wrong, too much for all")
    return fits[0], high


def choose_window(intervals: Vector) -> float:
    half = float(np.percentile(intervals, 5)) / 2
    return max(0.15, round(math.floor(min(0.3, half) / 0.05 + 1e-9) * 0.05, 2))


def choose_positive(heat: Vector) -> tuple[float, float]:
    """The weight of a contact of one kind, and the constant output of least loss."""
    p = float(heat.mean())
    positive = digits(min(20.0, (1 - p) / p))
    weight = 1 + (positive - 1) * heat
    return positive, digits(float((weight * heat).sum() / weight.sum()))


def choose_sides(
    gaps: Mapping[tuple[float, float], Vector],
) -> tuple[tuple[float, float], list[Row]]:
    """By (gap, window) the distance between both sides at every contact, or NaN.

    Compared on the contacts that all of them can use. A pair that loses more than a fifth
    of the contacts is no candidate: the frames of 30 Hz are too few for it.
    """
    share = {pair: float(np.isfinite(v).mean()) for pair, v in gaps.items()}
    candidates = [p for p in gaps if share[p] >= 0.8 * max(share.values())]
    common = np.isfinite(np.stack([gaps[p] for p in candidates])).all(0)
    middle = {p: float(np.median(gaps[p][common])) for p in candidates}
    least = min(middle.values())
    good = [p for p in candidates if middle[p] <= 1.1 * least]
    best = max(good, key=lambda p: (p[1], -middle[p]))
    rows = [
        dict(
            gap=p[0],
            window=p[1],
            share=share[p],
            contacts=int(common.sum()),
            median_m=middle.get(p),
            own_median_m=float(np.nanmedian(gaps[p])),
        )
        for p in gaps
    ]
    return best, rows


def choose_reach(shots: pd.DataFrame) -> tuple[tuple[float, float], dict[str, Row]]:
    own = shots[shots.hitter_source.isin(("ai", "singles")) & shots.reach_m.notna()]
    found = {s: describe(g.reach_m.to_numpy()) for s, g in own.groupby("stroke")}
    many = [d for d in found.values() if d["n"] >= ENOUGH]
    low, high = min(d["p5"] for d in many), max(d["p95"] for d in many)
    return outward(low, high, 0.05), found


# Condition E


def choose_stride(
    by_stride: Mapping[int, Mapping[str, Vector]], long: Sequence[int], clear: float
) -> tuple[int, list[Row]]:
    """``long``: the numbers of the flights of at least 0.2 seconds, in all clips."""
    rows: list[Row] = []
    first = 0
    for w, d in sorted(by_stride.items()):
        free = d["near"] >= clear - 1e-4
        first = first or int(free.sum())
        size = np.abs(d["acceleration"][free & (d["measured"] > 0)])
        rows.append(
            dict(
                stride=w,
                times=int(free.sum()),
                share=float(free.sum() / first),
                flights=float(np.isin(long, np.unique(d["flight"][free])).mean()),
                noise_mps2=float(np.percentile(size, 68)),
            )
        )
    kept = [r for r in rows if r["share"] >= 0.6 and r["flights"] >= 0.8]
    least = min(r["noise_mps2"] for r in kept)
    best = next(r for r in kept if r["noise_mps2"] <= least / 0.9)
    return int(best["stride"]), rows


def choose_clear(d: Mapping[str, Vector]) -> tuple[float, list[Row]]:
    size, near = np.linalg.norm(d["acceleration"], axis=1), d["near"]
    use = d["measured"] > 0
    quiet = float(np.median(size[use & (near >= FAR)]))
    edges = (0.0, *CLEARS, FAR)
    rows: list[Row] = []
    for low, high in zip(edges, edges[1:], strict=False):
        own = size[use & (near >= low - 1e-4) & (near < high - 1e-4)]
        middle = float(np.median(own))
        rows.append(
            dict(
                first=low,
                last=high,
                n=len(own),
                median_mps2=middle,
                over_quiet=middle / quiet,
            )
        )
    for clear in CLEARS:
        if all(r["over_quiet"] <= 1.25 for r in rows if r["first"] >= clear):
            return clear, rows
    return CLEARS[-1], rows


def choose_lags(noise: Mapping[int, Vector], times: Mapping[int, int]) -> list[int]:
    """``noise``: of the velocity by lag, one number for each component."""
    lags = [1] if np.percentile(np.abs(noise[1]), 68) <= 1 else []
    far = [lag for lag in (2, 3) if times[lag] >= 0.7 * times[1]]
    return lags + far[-1:]


def scale_of(residual: Vector) -> float:
    """The teacher itself is quadratic up to here."""
    x = np.abs(residual[np.isfinite(residual)])
    return digits(float(np.percentile(x, 95)))


# All of it


def flights_of(
    asked: tuple[Path, str, Row, Row, float],
) -> list[tuple[Row, dict[str, Vector]]]:
    teacher, name, row, copied, clear = asked
    native = Native(teacher, row["match"], name)
    return list(flight_rows(native, name, row, copied, clear=clear, shortest=0.3))


def intervals(clips: Sequence[Row]) -> dict[str, Vector]:
    """Seconds between contacts of one kind that follow each other within a play."""
    found: dict[str, list[float]] = {kind: [] for kind in KINDS}
    for row in clips:
        for first, last in row["known"]["shot"]:
            for kind in KINDS:
                own = [
                    e["frame"]
                    for e in row["events"]
                    if e["kind"] == kind and first <= e["frame"] <= last
                ]
                found[kind] += (np.diff(own) / FPS).tolist()
    return {kind: np.array(v) for kind, v in found.items()}


def heats(clips: Sequence[Clip], cfg: EventSettings) -> list[Vector]:
    """The targets of each kind at all times at which none can be missing."""
    maps = [heat_map(c.seconds, c.known, cfg)[:2] for c in clips]
    return [
        np.concatenate([heat[weight[:, k] > 0, k] for heat, weight in maps])
        for k in range(len(KINDS))
    ]


def velocity_noise(paths: Sequence[tuple[int, Vector]], lag: int) -> Vector:
    """What the smooth fit leaves of 60 Hz positions, as velocities over ``lag`` frames of
    30 Hz: every component, from residuals that start at a frame."""
    step, found = 2 * lag, []
    for start, residual in paths:
        moved = (residual[step:] - residual[:-step]) * FPS / step
        found.append(moved[start % 2 :: 2])
    joined = np.concatenate(found)
    every: Vector = joined[np.isfinite(joined).all(1)].ravel()
    return every


def moves(clip: Clip, lag: int, clear: float) -> NDArray[np.int64]:
    """The flight of every difference that the loss of the velocity takes."""
    free = np.where(clip.moving & (clip.near >= clear - 1e-4), clip.flight, -1)
    found: NDArray[np.int64] = free[lag:][
        (free[lag:] == free[:-lag]) & (free[lag:] >= 0)
    ]
    return found


def moving_flights(clip: Clip, lag: int, clear: float) -> Mask:
    found: Mask = np.isin(np.arange(len(clip.known.flights)), moves(clip, lag, clear))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="adopted version")
    parser.add_argument("--table", type=Path, required=True, help="allmatch-events-v1")
    parser.add_argument("--copied", type=Path, required=True, help="copied.json")
    parser.add_argument("--clock-error", type=float, required=True, help="frames, RMS")
    parser.add_argument("--workers", type=int, default=3, help="for the flights")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path, required=True, help="a new folder")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    table = FileRef(args.table, file_sha256(args.table))
    rows = read_table(table, table.read_json()["inputs_sha256"])
    copied = json.loads(args.copied.read_text())
    condition = load(CONDITIONS["e036-e"])
    cfg, physics = condition.events, condition.physics
    if cfg is None or physics is None:
        raise ValueError("Condition E has both")
    names = views(rows, "train")
    fk = LimbFK(args.ckpt)
    clips = [read_clip(args.teacher, n, rows[n], copied, fk) for n in names]
    values: dict[str, Row] = {}

    def value(name: str, new: object, old: object, **why: object) -> None:
        values[name] = dict(value=new, before=old, why=why)
        print(name, old, "->", new, json.dumps(why)[:600], flush=True)

    # Drag, which everything after it uses.
    asked = [(args.teacher, n, rows[n], copied, ENDS) for n in names]
    with ProcessPoolExecutor(args.workers) as pool:
        found_flights = list(pool.map(flights_of, asked, chunksize=2))
    flights = [row for own in found_flights for row, _ in own]
    paths = [
        (row["start"], residuals["spin"])
        for own in found_flights
        for row, residuals in own
        if "spin" in residuals
    ]
    flown = pd.DataFrame(flights)
    soft = ("match_001", "match_002", "match_003")
    flown["ball"] = np.where(flown.match.isin(soft), "soft", "hard")
    flown.to_csv(args.output / "flights.csv", index=False)
    drag = digits(float(flown.drag_drag.median()))
    value(
        "drag",
        drag,
        cfg.drag,
        all=describe(flown.drag_drag),
        with_spin=describe(flown.drag_spin),
        by_ball={b: describe(g.drag_drag) for b, g in flown.groupby("ball")},
        by_match={m: describe(g.drag_drag) for m, g in flown.groupby("match")},
        hard_minus_soft=between(flown, "drag_drag"),
        own_values=per_ball(flown, lambda g: digits(float(g.drag_drag.median()))),
        rms_m={m: describe(flown[f"rms_{m}_m"]) for m in ("gravity", "drag", "spin")},
    )
    cfg = with_values(cfg, drag=drag)

    # Times
    events = [e | dict(clip=n) for n in names for e in rows[n]["events"]]
    errors = np.array([np.hypot(e["frame_sigma"], args.clock_error) for e in events])
    sigma, wrong = choose_sigma(errors / FPS)
    value("sigma", sigma, cfg.sigma, error_p95_s=wrong, frames=describe(errors))
    apart = intervals([rows[n] for n in names])
    window = choose_window(np.concatenate([v for v in apart.values() if len(v)]))
    value(
        "tte_window",
        window,
        cfg.tte_window,
        seconds={kind: describe(v) for kind, v in apart.items()},
        all=describe(np.concatenate(list(apart.values()))),
        peak_distance_s={
            k: float(np.percentile(v, 1)) / 2 for k, v in apart.items() if len(v)
        },
    )
    value("tte_scale", digits(window / 3), cfg.tte_scale)
    cfg = with_values(cfg, sigma=sigma, tte_window=window)
    heat = heats(clips, cfg)
    chosen = [choose_positive(h) for h in heat]
    value(
        "positive",
        [c[0] for c in chosen],
        cfg.positive,
        mean_heat={k: float(h.mean()) for k, h in zip(KINDS, heat, strict=True)},
        times={k: len(h) for k, h in zip(KINDS, heat, strict=True)},
    )
    value("prior", [c[1] for c in chosen], cfg.prior)

    # The ball at a contact, from both sides
    kinds = np.array([c.kind for clip in clips for c in clip.known.contacts])
    grid = {}
    for gap, width in product(GAPS, WINDOWS):
        tried = with_values(cfg, side_gap=gap, side_window=width)
        found = []
        for clip in clips:
            place, _, sides = places(clip, tried)
            off = np.linalg.norm(place[:, 0] - place[:, 1], axis=-1)
            found.append(np.where(sides.all(1), off, np.nan))
        grid[gap, width] = np.concatenate(found)
    solid = kinds != KINDS.index("net")
    best, compared = choose_sides({p: v[solid] for p, v in grid.items()})
    value("side_gap", best[0], cfg.side_gap, pairs=compared)
    value("side_window", best[1], cfg.side_window)
    value("side_frames", 3, cfg.side_frames)
    cfg = with_values(cfg, side_gap=best[0], side_window=best[1])
    contacts = pd.DataFrame([row for c in clips for row in contact_rows(c, cfg)])
    contacts["ball"] = np.where(contacts.match.isin(soft), "soft", "hard")
    contacts.to_csv(args.output / "contacts.csv", index=False)
    both = contacts[contacts.before & contacts.after]
    shots = contacts[contacts.kind == "shot"]
    reach, by_stroke = choose_reach(shots)
    value(
        "reach",
        reach,
        cfg.reach,
        by_stroke=by_stroke,
        rule_only=describe(shots.reach_m[shots.hitter_source == "rule"]),
        both_sides=choose_reach(shots[shots.before & shots.after]),
        nearer_hand=choose_reach(
            shots.assign(reach_m=shots[["reach_m", "other_hand_m"]].min(axis=1))
        ),
    )
    apart_m = (shots.reach_m - shots.reach_triangulated_m).abs()
    value(
        "reach_scale",
        outward(0, float(apart_m.quantile(0.68)), 0.05)[1],
        cfg.reach_scale,
        difference_m=describe(shots.reach_m - shots.reach_triangulated_m),
        p68_m=float(apart_m.quantile(0.68)),
    )
    value("one_side", 0.5, cfg.one_side)

    # Flights
    measured: dict[int, dict[str, Vector]] = {}
    for stride in (1, 2, 3):
        parts = []
        for i, clip in enumerate(clips):
            part = differences(clip, stride, drag)
            parts.append(part | dict(flight=part["flight"] + 1000 * i))
        measured[stride] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(
        args.output / "differences.npz",
        **{f"{k}_{w}": v for w, d in measured.items() for k, v in d.items()},
    )
    long = [
        1000 * i + j
        for i, clip in enumerate(clips)
        for j, (a, b) in enumerate(clip.known.flights)
        if b - a >= 0.2
    ]
    clear, tried_clears = ENDS, []
    while clear not in tried_clears:
        tried_clears.append(clear)
        stride, strides = choose_stride(measured, long, clear)
        clear, bins = choose_clear(measured[stride])
    value("clear", clear, physics.clear, bins=bins, tried=tried_clears)
    value("stride", stride, physics.stride, strides=strides)
    noise = {lag: velocity_noise(paths, lag) for lag in (1, 2, 3)}
    times = {lag: sum(len(moves(c, lag, clear)) for c in clips) for lag in (1, 2, 3)}
    lags = choose_lags(noise, times)
    value(
        "lags",
        lags,
        physics.lags,
        noise_mps={k: describe(np.abs(v)) for k, v in noise.items()},
        p68_mps={k: float(np.percentile(np.abs(v), 68)) for k, v in noise.items()},
        times=times,
    )
    bounces = both[both.kind == "bounce"]
    middle = {m: float(g.height_m.median()) for m, g in bounces.groupby("match")}
    off = np.array(list(middle.values())) - RADIUS
    height = float(bounces.height_m.median())
    moved = max((off > 0).sum(), (off < 0).sum()) >= 5 and abs(height - RADIUS) > 0.02
    radius = digits(height) if moved else RADIUS
    value(
        "radius",
        radius,
        physics.radius,
        height_m=describe(bounces.height_m),
        by_match_median=middle,
        hard_minus_soft=between(bounces, "height_m"),
        own_values=per_ball(bounces, lambda g: digits(float(g.height_m.median()))),
    )
    fast = bounces[bounces.vz_before <= -2]
    fast = fast.assign(up=-fast.vz_after / fast.vz_before)
    up = fast.up
    across = np.hypot(fast.vx_after, fast.vy_after) / np.hypot(
        fast.vx_before, fast.vy_before
    )
    kept = {
        m: float((g.quantile(0.75) - g.quantile(0.25)) / g.median())
        for m, g in across.groupby(fast.match)
    }
    value(
        "restitution",
        rebounds(fast),
        physics.restitution,
        all=describe(up),
        by_ball={b: describe(g.up) for b, g in fast.groupby("ball")},
        by_match={m: describe(g.up) for m, g in fast.groupby("match")},
        hard_minus_soft=between(fast, "up"),
        own_values=per_ball(fast, rebounds),
        slow_left_out=int(len(bounces) - len(fast)),
        speed_across=describe(across),
        spread_across=kept,
        across_usable=all(v < 0.15 for v in kept.values()),
    )
    low = np.concatenate([_beside_bounces(c) for c in clips])
    under = max(0.0, radius - float(np.percentile(low, 5)))
    value(
        "floor_allowance",
        min(0.05, outward(0, under, 0.01)[1]),
        physics.floor_allowance,
        height_m=describe(low),
        below_radius=float((low < radius).mean()),
        by_match={
            m: describe(np.concatenate([_beside_bounces(c) for c in own]))
            for m, own in groupby(clips, key=lambda c: str(c.row["match"]))
        },
        all_play=describe(np.concatenate([c.ball[c.direct, 2] for c in clips])),
    )

    # What the teacher itself leaves
    d = measured[stride]
    quiet = (d["measured"] > 0) & (d["near"] >= clear - 1e-4)
    residual = d["residual"][quiet]
    value(
        "dynamics_scale",
        scale_of(residual),
        physics.dynamics_scale,
        m={a: describe(residual[:, i]) for i, a in enumerate("xyz")},
    )
    value("velocity_scale", scale_of(noise[lags[0]]), physics.velocity_scale)
    value(
        "height_scale",
        scale_of(bounces.height_m.to_numpy() - radius),
        physics.height_scale,
        own_values=per_ball(
            bounces, lambda g: scale_of(g.height_m.to_numpy() - radius)
        ),
    )
    value(
        "bounce_scale",
        scale_of(turning(fast).to_numpy()),
        physics.bounce_scale,
        mps=describe(turning(fast)),
        own_values=per_ball(fast, lambda g: scale_of(turning(g).to_numpy())),
    )
    lengths = np.array([b - a for c in clips for a, b in c.known.flights])
    empty = {
        f"velocity_{lag}": ~np.concatenate(
            [moving_flights(c, lag, clear) for c in clips]
        )
        for lag in lags
    }
    free = d["near"] >= clear - 1e-4
    numbers = [
        1000 * i + j for i, c in enumerate(clips) for j in range(len(c.known.flights))
    ]
    empty["dynamics"] = ~np.isin(numbers, np.unique(d["flight"][free]))
    for name, none in empty.items():
        print(name, "gets nothing from", int(none.sum()), "of", len(none), "flights")
    value(
        "shortest_flight",
        None,
        None,
        seconds=describe(lengths),
        without={k: describe(lengths[v]) for k, v in empty.items()},
    )
    joined = {k: describe(g.gap_m) for k, g in both.groupby("kind")}
    value(
        "contact_scale",
        scale_of(_gap_parts(clips, cfg)),
        physics.contact_scale,
        gap_m=joined,
        net_joins=joined["net"]["p50"] <= 2 * joined["bounce"]["p50"],
    )
    save_json(
        dict(
            table_sha256=table.sha256,
            copied_sha256=file_sha256(args.copied),
            clock_error_frames=args.clock_error,
            clips=len(names),
            values=values,
        ),
        args.output / "values.json",
    )


def _beside_bounces(clip: Clip) -> Vector:
    """The heights of the ball within 50 ms of a bounce."""
    at = [c.seconds for c in clip.known.contacts if c.kind == KINDS.index("bounce")]
    if not at:
        return np.zeros(0)
    close: Mask = np.abs(clip.seconds[:, None] - np.array(at)).min(1) <= 0.05
    found: Vector = clip.ball[close & clip.direct, 2]
    return found


def _gap_parts(clips: Sequence[Clip], cfg: EventSettings) -> Vector:
    parts = []
    for clip in clips:
        place, _, sides = places(clip, cfg)
        parts.append((place[:, 0] - place[:, 1])[sides.all(1)].ravel())
    return np.concatenate(parts)


if __name__ == "__main__":
    main()
