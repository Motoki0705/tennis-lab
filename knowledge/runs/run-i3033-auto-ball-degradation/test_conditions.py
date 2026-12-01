from __future__ import annotations

import conditions as design
import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.coverage import BallSamples


def test_mask_and_recovery_select_direct_samples_and_use_annotation_coordinates() -> (
    None
):
    xyz: NDArray[np.float32] = np.arange(21, dtype=np.float32).reshape(7, 3)
    annotated = np.array([True, False, True, True, True, True, True])
    detected = np.array([True, True, False, False, False, False, False])
    detector_available = np.array([True, True, True, False, False, False, False])
    data = design.ClipBalls(
        0,
        BallSamples(xyz, annotated, annotated),
        {"baseline": BallSamples(-xyz, detected, detector_available)},
        {"serve": (5,)},
    )

    for spec, expected in (
        (design.Condition("mask", "detector-mask", track="baseline"), [0]),
        (design.Condition("recover", "recovery", 1, track="baseline"), [0, 4, 5, 6]),
    ):
        replay, _ = design.apply_condition(data, spec, max_gap=12, outlier_m=10)
        np.testing.assert_array_equal(np.flatnonzero(replay.observed), expected)
        np.testing.assert_array_equal(replay.available, replay.observed)
        np.testing.assert_array_equal(replay.positions[expected], xyz[expected])


def test_generator_uses_pcg64_keyed_by_seed_clip_and_stream() -> None:
    assert design.generator(3034, 7, 2).bit_generator.random_raw(3).tolist() == [
        2276641568653004438,
        294234192338738136,
        2763583709458241205,
    ]


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("family", "value", "placement", "expected_stream"),
    [
        ("uniform", 0.1, "", 0),
        ("gap", 3, "before", 1),
        ("gap", 3, "after", 1),
        ("gap", 3, "random", 2),
        ("gaussian", 0.03, "", 3),
        ("outlier", 0.1, "", 4),
    ],
    ids=["uniform", "gap-before", "gap-after", "gap-random", "gaussian", "outlier"],
)
def test_registered_degradation_uses_the_assigned_rng_stream(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    value: float | int,
    placement: str,
    expected_stream: int,
) -> None:
    valid: NDArray[np.bool_] = np.ones(30, dtype=bool)
    ball = BallSamples(np.ones((30, 3), dtype=np.float32), valid, valid)
    data = design.ClipBalls(7, ball, {}, {"serve": (13,)})
    spec = design.Condition("seeded", family, value, 3035, placement=placement)
    requests: list[tuple[int, int, int]] = []

    def capture(seed: int, clip_index: int, stream: int) -> np.random.Generator:
        requests.append((seed, clip_index, stream))
        return np.random.default_rng(23)

    monkeypatch.setattr(design, "generator", capture)

    design.apply_condition(data, spec, max_gap=12, outlier_m=10)

    assert requests == [(3035, 7, expected_stream)]
