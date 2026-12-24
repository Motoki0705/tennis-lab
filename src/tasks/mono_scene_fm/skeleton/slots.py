"""One camera, sampled at 30 Hz. Keep the detector's real rows across gaps."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.utils.schema.court import HALF_DOUBLES_WIDTH, HALF_LENGTH

from ..features.inputs import Row

VERSION = "m001-skeleton-v2"
SIDE_MARGIN = 1.0
END_MARGIN = 5.0
SPEED = 8.0


def _join(
    column: np.ndarray,
    candidate: int,
    valid: np.ndarray,
    xy: np.ndarray,
    *,
    extra: np.ndarray | None = None,
) -> float | None:
    # Earlier (longer) tracks own overlaps. Check every boundary, including
    # both ends when inserting a shorter track into a hole.
    t = np.arange(len(column))
    old = (column >= 0) & valid[column, t]
    new = valid[candidate] if extra is None else extra
    if extra is None and (old & new).sum() > 5:
        return None
    take = new & (column < 0)
    times = np.flatnonzero(old | take)
    edges = np.flatnonzero(np.diff(take[times]))
    if not len(edges):
        return None
    before, after = times[edges], times[edges + 1]
    rows = np.where(take, candidate, column)
    delta = xy[rows[before], before] - xy[rows[after], after]
    steps = np.linalg.norm(delta, axis=-1)
    if np.any(steps > 1 + SPEED * (after - before) / 30):
        return None
    return float(steps.sum())


def assign(
    rows: np.ndarray, xy: np.ndarray, valid: np.ndarray, *, per_side: int = 2
) -> tuple[np.ndarray, Row]:
    """Candidate x time -> time x slot. Unobserved rows are -1."""
    if (
        xy.shape != (*rows.shape, 2)
        or valid.shape != rows.shape
        or np.any(valid & (rows < 0))
    ):
        raise ValueError("Footpoints must belong to observed detections")
    votes = np.sign(np.where(valid, xy[..., 1], 0)).sum(1)
    if (votes == 0).any():
        raise ValueError("No majority for court side")
    frames = rows.shape[1]
    t = np.arange(frames)
    slots = np.full((frames, 4), -1, np.int64)
    report: Row = dict(dropped=[], joined=[], single=[], columns=[])
    for side, base in [(-1, 0), (1, 2)]:
        columns: list[np.ndarray] = []
        team = np.flatnonzero(votes * side > 0).tolist()
        for i in sorted(team, key=lambda k: -int(valid[k].sum())):
            options = [
                (d, j)
                for j, col in enumerate(columns)
                if (d := _join(col, i, valid, xy)) is not None
            ]
            if options:
                distance, j = min(options)
                col = columns[j]
                report["joined"].append(
                    dict(
                        track=i,
                        into=np.unique(col[col >= 0]).tolist(),
                        distance_m=distance,
                    )
                )
                col[(col < 0) & (rows[i] >= 0)] = i
            elif len(columns) < per_side:
                columns.append(np.where(rows[i] >= 0, i, -1))
            else:
                report["dropped"].append(i)
        if not columns:
            continue
        x = [xy[c, t, 0] for c in columns]
        keep = [(c >= 0) & valid[c, t] for c in columns]
        medians = [float(np.median(a[b])) for a, b in zip(x, keep, strict=True)]
        if len(columns) == 1:
            report["single"].append(side)
            slot = [base + int(medians[0] >= 0)]
        else:
            common = np.flatnonzero(keep[0] & keep[1])
            key = [a[common[0]] for a in x] if len(common) else medians
            if key[0] == key[1]:
                raise ValueError("Equal X in slot ordering")
            slot = [base, base + 1] if key[0] < key[1] else [base + 1, base]
        for dest, col in zip(slot, columns, strict=True):
            used = np.flatnonzero(col >= 0)
            slots[used, dest] = rows[col[used], used]
            report["columns"].append(
                dict(slot=dest + 1, tracks=np.unique(col[used]).tolist())
            )
    return slots, report


def supplement(
    first: np.ndarray,
    rows: np.ndarray,
    selected: np.ndarray,
    xy: np.ndarray,
    valid: np.ndarray,
    *,
    occupied: Sequence[bool] = (True,) * 4,
) -> tuple[np.ndarray, list[Row]]:
    """Attach rejected real observations to the frozen first-stage slots.

    A slot that is not ``occupied`` has no player and stays empty.
    """
    # Identify the raw tracks of the retained anchors via detector row,
    # not via any global player number.
    match = (first.T[:, None, :] == rows[None]) & (first.T[:, None, :] >= 0)
    if not np.array_equal(match.sum(1), first.T >= 0):
        raise ValueError("First-stage detector rows must have unique raw tracks")
    if not len(rows):
        return first.copy(), []
    columns = np.where(first.T >= 0, match.argmax(1), -1)
    outside_selection = (rows >= 0) & ~selected
    if (match & outside_selection[None]).any():
        raise ValueError("First-stage row outside player selection")
    votes = np.sign(np.where(valid, xy[..., 1], 0)).sum(1)
    inside = (
        np.abs(xy) <= [HALF_DOUBLES_WIDTH + SIDE_MARGIN, HALF_LENGTH + END_MARGIN]
    ).all(-1)
    dwell = (valid & inside & outside_selection).sum(1)
    allowed = valid & outside_selection
    log: list[Row] = []
    for side, base in [(-1, 0), (1, 2)]:
        group = [j for j in range(base, base + 2) if occupied[j]]
        candidates = np.flatnonzero((votes * side > 0) & (dwell > 0))
        for i in sorted(candidates.tolist(), key=lambda k: -int(dwell[k])):
            # A track contributing first-stage rows cannot also create a teammate.
            known = np.flatnonzero(match[:, i].any(1)).tolist()
            empty = [j for j in group if (columns[j] < 0).all()]
            if empty and not known:
                j = empty[0]
                distance = 0.0
            else:
                # Retain the original valid anchors, only restrict the new row.
                options = [
                    (d, j)
                    for j in group
                    if (not known or j in known)
                    and (d := _join(columns[j], i, valid, xy, extra=allowed[i]))
                    is not None
                ]
                if not options:
                    continue
                distance, j = min(options)
            take = (columns[j] < 0) & outside_selection[i]
            columns[j, take] = i
            log.append(
                dict(slot=j + 1, raw_row=i, frames=int(take.sum()), distance_m=distance)
            )
    t = np.arange(rows.shape[1])
    return np.where(columns >= 0, rows[columns, t], -1).T, log
