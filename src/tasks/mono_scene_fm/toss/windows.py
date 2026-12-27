"""Estimate a search window only. Visible separation still needs the video."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..configuration.generation import TossSettings
from ..generate_dataset.inputs import Arrays


@dataclass(frozen=True)
class Estimate:
    frame: int | None
    wrist: int | None
    reason: str


def estimate(data: Arrays, server: int, start: int, serve: int) -> Estimate:
    rows = slice(start, serve)
    ball = data["ball_3d"][rows]
    wrists = data["player_kp_3d"][server, rows, 9:11]
    valid = data["ball_3d_valid"][rows] & np.isfinite(ball).all(axis=1)
    visible = data["player_kp_3d_vis"][server, rows, 9:11] & np.isfinite(wrists).all(
        axis=2
    )
    distance = np.linalg.norm(ball[:, None] - wrists, axis=2)
    rise = False
    for i in range(1, len(ball) - 4):
        span = slice(i - 1, i + 5)
        z = ball[i : i + 5, 2]
        if not valid[span].all() or not (np.diff(z) > 0).all() or z[-1] - z[0] < 0.16:
            continue
        rise = True
        # Compare both wrists over the same part of the upward motion.
        both = visible[span].all(axis=1)
        if both.sum() < 2:
            continue
        medians = np.median(distance[span][both], axis=0)
        hand = int(medians.argmin())
        if medians[1 - hand] - medians[hand] < 0.10:
            continue
        if (
            visible[i - 1 : i + 1, hand].all()
            and distance[i - 1, hand] <= 0.28 < distance[i, hand]
        ):
            return Estimate(start + i, 9 + hand, "crossing")
    return Estimate(None, None, "no_clear_crossing" if rise else "no_valid_rise")


def window(
    start: int,
    serve: int,
    center: int | None,
    cfg: TossSettings,
    *,
    retry: bool = False,
) -> list[int]:
    if start >= serve:
        raise ValueError("No pre-serve video")
    if retry or center is None:
        return list(range(start, serve, cfg.retry_stride if retry else cfg.stride))
    if not start <= center < serve:
        raise ValueError("Estimate outside pre-serve window")
    return list(
        range(max(start, center - cfg.radius), min(serve, center + cfg.radius + 1))
    )
