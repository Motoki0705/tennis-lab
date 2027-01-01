"""クリップごとの件数から、全体・設置別の割合と、クリップを選び直した 95% 区間を求める。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

DRAWS, SEED = 2000, 5086
Rate = Callable[[dict[str, np.ndarray]], np.ndarray]


def ratio(top: str, *bottom: str) -> Rate:
    return lambda count: count[top] / np.maximum(sum(count[name] for name in bottom), 1e-12)


def f1(hit: str, truth: str, given: str) -> Rate:
    return lambda count: 2 * count[hit] / np.maximum(count[truth] + count[given], 1e-12)


def draws(setups: list[str]) -> np.ndarray:
    """[DRAWS, クリップ] それぞれのクリップを何回使うか。設置ごとに同じ本数を選び直す。"""
    random = np.random.default_rng(SEED)
    names = np.array(setups)
    weights = np.zeros((DRAWS, len(names)))
    for setup in sorted(set(setups)):
        members = np.flatnonzero(names == setup)
        picks = members[random.integers(0, len(members), (DRAWS, len(members)))]
        for row, chosen in zip(weights, picks, strict=True):
            np.add.at(row, chosen, 1)
    return weights


def report(counts: list[dict[str, int]], setups: list[str], rates: dict[str, Rate]) -> dict[str, dict[str, object]]:
    """counts はクリップごと。割合ごとに、全体の値・95% 区間・設置別の値を返す。"""
    names = sorted(counts[0])
    table = np.array([[count[name] for name in names] for count in counts], float)
    resampled = draws(setups) @ table
    result: dict[str, dict[str, object]] = {}
    for label, rate in rates.items():
        value = float(rate(dict(zip(names, table.sum(0), strict=True))))
        spread = rate(dict(zip(names, resampled.T, strict=True)))
        groups = {setup: float(rate(dict(zip(names, table[np.array(setups) == setup].sum(0), strict=True)))) for setup in sorted(set(setups))}
        result[label] = {"value": value, "low": float(np.percentile(spread, 2.5)), "high": float(np.percentile(spread, 97.5)), "by_setup": groups}
    return result


def total(counts: list[dict[str, int]]) -> dict[str, int]:
    return {name: int(sum(count[name] for count in counts)) for name in sorted(counts[0])}
