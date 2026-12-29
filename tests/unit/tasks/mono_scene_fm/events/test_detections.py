"""Contacts that a network has found, against true ones at known times."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.events import detections
from src.tasks.mono_scene_fm.events.detections import (
    FRAME,
    Said,
    best_threshold,
    count,
    f1,
    hitters,
    over_views,
    pairs,
    peaks,
    read,
    summed,
)
from src.tasks.mono_scene_fm.selfcorrect.contacts import RATE
from tests.support.tasks.mono_scene_fm.rally import FIRST, RETURN, SERVE, clock, known

TIME = clock() / RATE
SIGMA = 0.04
SHOT, BOUNCE = 0, 1


def said(*contacts: tuple[int, float, float, int]) -> Said:
    """Gaussians: the kind, the frame of cam0, the height, and the slot that hit."""
    heat = np.full((len(TIME), 3), 1e-4)
    hitter = np.zeros((len(TIME), 4))
    for kind, frame, height, slot in contacts:
        bell = height * np.exp(-0.5 * ((TIME - frame / RATE) / SIGMA) ** 2)
        heat[:, kind] = np.maximum(heat[:, kind], bell)
        hitter[np.abs(TIME - frame / RATE) < 0.1, slot] = 5
    return Said(TIME, np.log(heat / (1 - heat)), hitter)


def test_a_gaussian_gives_its_time_between_the_frames() -> None:
    # The steps around the last one are not equal.
    for frame in (30.0, 30.7, 31.4, 79.3):
        (peak,) = peaks(said((SHOT, frame, 0.8, 0)), SHOT)
        assert peak.seconds == pytest.approx(frame / RATE, abs=1e-6)
    level = said((SHOT, 30.0, 0.8, 0))
    level.logits[14:18, SHOT] = 3
    (peak,) = peaks(level, SHOT)
    assert 14 <= peak.frame <= 17


def test_of_two_peaks_of_one_kind_at_once_the_higher_one_stays() -> None:
    double = said((SHOT, 30.0, 0.5, 0), (SHOT, 40.0, 0.8, 0), (SHOT, 91.0, 0.3, 0))
    assert [p.probability for p in peaks(double, SHOT)] == pytest.approx(
        [0.8, 0.3], abs=1e-3
    )
    assert peaks(double, BOUNCE) == []  # below the lowest threshold


def test_as_many_pairs_as_possible_and_then_the_closest() -> None:
    # The nearest partner of the first one is that of the second one, too.
    found, true = np.array([1.00, 1.05]), np.array([1.04, 1.10])
    assert pairs(found, true, 0.0667) == [(0, 0), (1, 1)]
    assert pairs(np.array([1.0, 1.03]), np.array([1.04]), 0.0667) == [(1, 0)]
    assert pairs(np.array([1.0]), np.array([1.2]), 0.0667) == []
    assert pairs(np.array([]), true, 0.0667) == []


def test_what_counts_as_found() -> None:
    late = 1.5 * FRAME * RATE
    network = said(
        (SHOT, SERVE, 0.9, 1),
        (SHOT, RETURN + late, 0.9, 3),  # late, and by the partner
        (SHOT, 130.0, 0.6, 0),  # nothing was there
        (SHOT, 5.0, 0.6, 0),  # nobody knows
    )
    row = count(network, known(), SHOT, 0.5)
    assert row["true"] == 2 and (row["pairs_1"], row["pairs_2"]) == (1, 2)
    assert (row["found_1"], row["found_2"]) == (3, 3)
    assert (row["hits_1"], row["hits_2"]) == (1, 1)
    assert row["late_2"] == pytest.approx(1.5 * FRAME, abs=1e-4)
    assert count(network, known(), SHOT, 0.7)["found_2"] == 2
    bounces = count(network, known(), BOUNCE, 0.5)
    assert (bounces["true"], bounces["found_2"]) == (2, 0) and "hits_1" not in bounces
    # Without any threshold: who hit at the true times.
    named = hitters(network, known())
    assert [named[k] for k in ("asked", "right", "right_side")] == [2, 1, 2]


def test_a_doubtful_hitter_is_not_counted_among_the_sure_ones() -> None:
    network = said((SHOT, SERVE, 0.9, 1), (SHOT, RETURN, 0.9, 3))
    network.hitter[TIME > 50 / RATE, 2] = 4.5  # 0.62 for the wrong one, 0.37 for this
    named = hitters(network, known())
    assert [named[f"asked_{p}"] for p in detections.SURE] == [2, 1, 1]
    assert [named[f"right_{p}"] for p in detections.SURE] == [1, 1, 1]


def test_the_hitter_is_named_in_the_slots_of_the_teacher(tmp_path: Path) -> None:
    network = said((SHOT, SERVE, 0.9, 0))
    path = tmp_path / "view.npz"
    np.savez(path, logits=network.logits, hitter=network.hitter)
    # The network has the two near players the other way round.
    assert hitters(read(path, TIME, [1, 0, 2, 3]), known())["right"] == 1
    assert hitters(read(path, TIME, [0, 1, 2, 3]), known())["right"] == 0
    with pytest.raises(ValueError, match="expected 99 times"):
        read(path, TIME[:-1], [0, 1, 2, 3])


def kinds(pairs_2: float, found_2: float, true: float) -> dict[str, float]:
    row = dict(true=true)
    for n in (1, 2):
        row |= {f"pairs_{n}": pairs_2, f"found_{n}": found_2}
        row |= {f"late_{n}": 0.0, f"off_{n}": 0.01 * pairs_2, f"hits_{n}": pairs_2 / 2}
    return row


def test_clips_are_added_up_after_their_views() -> None:
    counts = over_views(
        [("a", kinds(2, 2, 2)), ("a", kinds(0, 2, 2)), ("b", kinds(3, 4, 4))]
    )
    assert counts["a"]["pairs_2"] == 1
    total = summed(counts)
    assert f1(total, 2) == pytest.approx(2 * 4 / (6 + 6))


def everything(clips: dict[str, Any]) -> dict[str, Any]:
    named = dict(asked=2.0, right=1.0, right_side=2.0)
    named |= {f"{n}_{p}": 1.0 for n in ("asked", "right") for p in detections.SURE}
    asked = {c: named for c in clips}
    return dict(shot=clips, bounce=clips, net=clips, hitter=asked)


def test_two_runs_are_compared_draw_by_draw() -> None:
    better = everything({c: kinds(3, 4, 4) for c in "abc"})
    worse = everything({c: kinds(2, 4, 4) for c in "abc"})
    found = detections.scores(better)
    assert found["f1_2/shot"]["mean"] == pytest.approx(0.75)
    assert found["macro_f1_1"]["mean"] == pytest.approx(0.75)
    assert found["hit_f1_2"]["mean"] == pytest.approx(0.375)
    assert found["off_ms/net"]["mean"] == pytest.approx(10)
    assert found["hitter"]["mean"] == 0.5 and found["hitter_side"]["mean"] == 1
    assert found["hitter_sure/0.7"]["mean"] == 1
    assert found["hitter_covers/0.7"]["mean"] == 0.5
    gain = detections.scores(better, worse)["recall_2/shot"]
    assert gain["mean"] == pytest.approx(0.25)
    assert gain["ci95"] == pytest.approx([0.25, 0.25]) and gain["rallies"] == 3
    with pytest.raises(ValueError, match="the same clips"):
        detections.scores(better, everything({c: kinds(2, 4, 4) for c in "abd"}))


def test_a_kind_that_is_nowhere_has_no_number() -> None:
    run = everything({c: kinds(3, 4, 4) for c in "ab"})
    run["net"] = {"a": kinds(0, 0, 0), "b": kinds(0, 0, 1)}
    found = detections.scores(run)
    assert found["f1_2/net"]["mean"] == 0
    assert found["f1_2/net"]["draws"] < 10_000 == found["f1_2/shot"]["draws"]
    run["net"]["b"] = kinds(0, 0, 0)
    empty = detections.scores(run)
    assert empty["f1_2/net"]["mean"] is None and empty["macro_f1_2"]["mean"] is None


def test_the_threshold_is_the_middle_one_of_the_best() -> None:
    f = {0.1: 1.0, 0.2: 3.0, 0.3: 3.0, 0.4: 3.0, 0.5: 2.0}
    assert best_threshold({t: dict(a=kinds(p, 4, 4)) for t, p in f.items()}) == 0.3
    nothing = {t: dict(a=kinds(0, 0, 4)) for t in f}
    assert best_threshold(nothing) == 0.3


def test_the_first_bounce_is_where_the_rally_has_it() -> None:
    row = count(said((BOUNCE, FIRST, 0.9, 0)), known(), BOUNCE, 0.5)
    assert (row["pairs_1"], row["found_1"], row["true"]) == (1, 1, 2)
    assert row["off_1"] == pytest.approx(0, abs=1e-5)
