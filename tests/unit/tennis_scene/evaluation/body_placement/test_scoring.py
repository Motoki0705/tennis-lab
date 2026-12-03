from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement.heading import player_frame_keys
from src.tennis_scene.evaluation.body_placement.scoring import (
    MAX_LOSS,
    ClipPrediction,
    HeadingReference,
    PairedStatistic,
    decision,
    pooled_heading,
    score_clip,
    summarize,
)


def reference(degrees: NDArray[np.float64], fps: float = 20) -> HeadingReference:
    players, count = degrees.shape
    frames: NDArray[np.int64] = np.arange(count, dtype=np.int64)
    keys = player_frame_keys(
        {
            "player_ids": 2 * np.arange(players, dtype=np.int64) + 7,
            "frame": frames,
            "time_s": frames / fps,
            "body_segment_id": np.zeros(degrees.shape, np.int32),
        }
    )
    return HeadingReference(
        keys,
        np.deg2rad(degrees),
        np.isfinite(degrees),
        np.ones((players, count - 1), bool),
    )


def test_clip_bootstrap_keeps_heading_and_fixed_point_cohorts_paired() -> None:
    short = reference(np.zeros((1, 4)))
    base = ClipPrediction(
        short.keys,
        np.array([[True, False, False, True]]),
        np.deg2rad([[135, np.nan, np.nan, 30]]),
        np.array([4, np.nan, np.nan, 9]).reshape(1, 4, 1, 1),
    )
    cand = ClipPrediction(
        short.keys,
        np.array([[True, True, False, True]]),
        np.deg2rad([[10, 170, np.nan, 20]]),
        np.array([5, 50, np.nan, np.nan]).reshape(1, 4, 1, 1),
    )
    first = score_clip("short", 20, short, base, cand)
    assert (
        first.baseline["missing_episodes"] == first.candidate["missing_episodes"] == 1
    )
    assert first.baseline["severe_135_frames"] == 1
    assert first.candidate["severe_135_frames"] == 0
    assert first.baseline["fixed_point_p95_px"] == 4
    assert first.candidate["fixed_point_p95_px"] == 5
    assert first.candidate["new_missing_fixed_points"] == 1
    assert first.support["heading_common"] == 2
    assert first.support["heading_candidate_available"] == 3

    long = reference(np.zeros((1, 8)))
    same = ClipPrediction(
        long.keys,
        np.array([[True] * 7 + [False]]),
        np.deg2rad(np.full((1, 8), 8.0)),
        np.full((1, 8, 1, 1), np.nan),
    )
    rows = [first, score_clip("long", 20, long, same, same)]
    summary = summarize(rows)
    coverage = summary["mesh_coverage_pct"]
    assert coverage is not None
    assert coverage.baseline == 75
    assert coverage.delta == pytest.approx(100 / 12)
    assert coverage.delta_ci95 == (0, 25)
    p95 = summary["heading_p95_deg"]
    assert p95 is not None
    assert p95.baseline == pytest.approx(68.875)
    assert p95.delta_ci95 == pytest.approx((-110.25, 0))
    assert pooled_heading(rows)["baseline"]["p95_deg"] == pytest.approx(93)


def test_turn_loss_counts_missing_and_new_reversal_on_frozen_windows() -> None:
    heading = np.array([[0, 8, 18, 36, 50, 60, 68.0]] * 3)
    frozen = reference(heading)
    base = ClipPrediction(
        frozen.keys,
        np.ones_like(heading, bool),
        np.deg2rad(heading),
        np.full((*heading.shape, 1, 1), np.nan),
    )
    changed = np.array(
        [
            [0, -4, -14, -30, -46, -62, -68],
            [0, 8, np.nan, 36, 50, 60, 68],
            [0, 8, 18, 28, 38, 58, 68],
        ]
    )
    cand = replace(base, heading_rad=np.deg2rad(changed))
    scores = score_clip("turns", 20, frozen, base, cand)
    assert scores.support["turn_windows"] == 3
    assert scores.support["turn_paired_events"] == 2
    assert scores.candidate["new_missing_turns"] == 1
    assert scores.candidate["new_reversed_turns"] == 1
    np.testing.assert_allclose(scores.turn_amplitudes[1], [-1, 1])
    assert scores.candidate["turn_abs_peak_p95_frames"] == pytest.approx(2)


def test_same_shaped_arrays_with_changed_body_segment_keys_are_rejected() -> None:
    frozen = reference(np.zeros((1, 3)))
    result = ClipPrediction(
        frozen.keys, np.ones((1, 3), bool), np.zeros((1, 3)), np.zeros((1, 3, 1, 1))
    )
    other_keys = frozen.keys.copy()
    other_keys["body_segment_id"][0, 2] = 1
    with pytest.raises(ValueError, match="row keys"):
        score_clip(
            "different segment", 20, frozen, result, replace(result, keys=other_keys)
        )


@pytest.mark.parametrize(
    ("changes", "eligible"),
    [
        ({}, False),
        ({"mesh_coverage_pct": (0.1, 0.5), "heading_p95_deg": (0.1, 1)}, True),
        ({"severe_135_frames": (-3, -1), "missing_episodes": (-2, 0)}, True),
        ({"mesh_coverage_pct": (0.1, 0.5), "missing_episodes": (0, 1)}, False),
        ({"mesh_coverage_pct": (0.1, 0.5), "fixed_point_p95_px": (-1, 1.01)}, False),
        ({"severe_135_frames": (-3, -1), "turn_amplitude_p10": (-0.11, 0.1)}, False),
        ({"severe_135_frames": (-3, -1), "new_missing_turns": (0, 1)}, False),
    ],
)
def test_decision_uses_paired_ci_and_all_noninferiority_margins(
    changes: dict[str, tuple[float, float]],
    eligible: bool,
) -> None:
    zero = PairedStatistic(0, 0, 0, (0, 0), (0, 0), (0, 0), 11)
    stats: dict[str, PairedStatistic | None] = {
        metric: replace(zero, delta_ci95=changes.get(metric, (0, 0)))
        for metric in MAX_LOSS
    }
    assert decision(stats)["eligible"] is eligible
