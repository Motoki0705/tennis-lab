from __future__ import annotations

from fractions import Fraction

from src.tennis_scene.analytics.point_outcome.sequence.path_intervals import (
    LOST,
    OUTSIDE,
    WON,
    Interval,
    StatisticArc,
    StatisticPaths,
    path_interval,
    uncertain_windows,
)


def test_fractional_bounds_preserve_connections_and_skip_layers() -> None:
    # Enumerating the two paths gives (1 win, 2 eligible) and (2 wins, 3 eligible).
    paths = StatisticPaths(
        (0,),
        (
            (StatisticArc(0, 1, 1, 1), StatisticArc(0, 2, 1, 0)),
            (StatisticArc(1, 4, 3, 0), StatisticArc(2, 3, 2, 1)),
            (StatisticArc(3, 4, 3, 1),),
            (),
        ),
        frozenset({0, 1}),
    )
    assert path_interval(paths, (LOST, WON), rate=True) == Interval(
        Fraction(1, 2),
        Fraction(2, 3),
        False,
    )
    assert path_interval(paths, (LOST, WON), rate=True, independent=True) == Interval(
        Fraction(0),
        Fraction(1),
        False,
    )
    assert path_interval(paths, (LOST, WON), rate=False) == Interval(
        Fraction(1), Fraction(2)
    )
    assert uncertain_windows(paths, (LOST, WON)) == 2


def test_empty_sample_does_not_supply_a_percentage() -> None:
    paths = StatisticPaths((0,), ((StatisticArc(0, 1, 1, 0),), ()), frozenset({0}))
    assert path_interval(paths, (OUTSIDE | WON,), rate=True) == Interval(
        Fraction(1),
        Fraction(1),
        True,
    )
    assert path_interval(paths, (OUTSIDE | LOST,), rate=True) == Interval(
        Fraction(0),
        Fraction(0),
        True,
    )
    assert path_interval(paths, (OUTSIDE,), rate=True) == Interval(None, None, True)
