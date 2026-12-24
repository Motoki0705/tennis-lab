"""Offsets from sound: sign, robustness, and refusing to guess."""

import numpy as np
import pytest

from src.tennis_scene.human_annotation.audio_sync import (
    SoundTrack,
    build_sound_track,
    estimate_lag,
    propose_offsets,
)
from tests.support.tennis_scene.human_annotation.audio_sync_inputs import (
    SAMPLE_RATE,
    record_hits,
)


def track(samples: np.ndarray) -> SoundTrack:
    return build_sound_track(samples, sample_rate=SAMPLE_RATE, envelope_rate=100.0)


def pulses(size: int, heights: dict[int, float]) -> SoundTrack:
    rise: np.ndarray = np.zeros(size, dtype=np.float32)
    for position, height in heights.items():
        rise[position] = height
    return SoundTrack(100.0, rise)


def test_offsets_follow_the_project_convention_despite_wind_and_gain(
    rng: np.random.Generator,
) -> None:
    # local = shared + offset, so a camera started earlier has the larger offset.
    # Relative to camera 0 (started at 1.0): 2.35 s earlier and 0.62 s later.
    tracks = [
        track(record_hits(rng, start_sec=1.0, wind=0.3)),
        track(record_hits(rng, start_sec=-1.35, gain=0.1, wind=0.6)),
        track(record_hits(rng, start_sec=1.62, gain=3.0, wind=0.1)),
    ]
    proposal = propose_offsets(
        tracks, [0.5, 0.0, 0.0], reference_index=0, rebase=False
    )
    assert proposal.qualities == ["reference", "clear", "clear"]
    assert proposal.offsets_sec == pytest.approx([0.5, 2.85, -0.12], abs=0.01)
    assert proposal.reference_index == 0


def test_loud_sounds_beside_single_cameras_do_not_decide(
    rng: np.random.Generator,
) -> None:
    # Two of them together would outweigh all hits if loudness counted as it is.
    for _ in range(3):
        tracks = [
            track(record_hits(rng, start_sec=start, knocks=4)) for start in (1.0, -1.35)
        ]
        proposal = propose_offsets(tracks, [0.0, 0.0], reference_index=0, rebase=False)
        assert proposal.qualities[1] != "none"
        assert proposal.offsets_sec[1] == pytest.approx(2.35, abs=0.01)


def test_another_reference_gives_the_same_relative_offsets(
    rng: np.random.Generator,
) -> None:
    tracks = [
        track(record_hits(rng, start_sec=1.0)),
        track(record_hits(rng, start_sec=-1.35, wind=0.6)),
    ]
    proposal = propose_offsets(tracks, [0.0, 7.0], reference_index=1, rebase=False)
    assert proposal.qualities == ["clear", "reference"]
    assert proposal.offsets_sec == pytest.approx([7.0 - 2.35, 7.0], abs=0.01)


def test_unmatched_and_silent_cameras_keep_their_offsets(
    rng: np.random.Generator,
) -> None:
    another_match = tuple(np.sort(rng.uniform(1.0, 35.0, 12)))
    tracks = [
        track(record_hits(rng, start_sec=0.0)),
        track(record_hits(rng, start_sec=0.0, hits_sec=another_match)),
        None,
    ]
    proposal = propose_offsets(
        tracks, [0.0, 4.25, -3.5], reference_index=0, rebase=False
    )
    assert proposal.qualities == ["reference", "none", "silent"]
    assert proposal.offsets_sec == [0.0, 4.25, -3.5]


def test_rebase_starts_the_shared_clock_with_the_last_camera(
    rng: np.random.Generator,
) -> None:
    tracks = [
        track(record_hits(rng, start_sec=start)) for start in (1.0, -1.35, 1.62)
    ]
    proposal = propose_offsets(tracks, [0.5, 0.0, 0.0], reference_index=0, rebase=True)
    assert proposal.offsets_sec == pytest.approx([0.62, 2.97, 0.0], abs=0.01)


@pytest.mark.parametrize(
    ("second_match", "quality"), [(0.25, "clear"), (0.5, "weak"), (0.8, "none")]
)
def test_a_lag_is_trusted_only_when_no_other_one_fits_almost_as_well(
    second_match: float, quality: str
) -> None:
    # One pulse in the reference fits two places in the other camera, 4 s apart.
    reference = pulses(4000, {1000: 1.0})
    other = pulses(4000, {1150: 1.0, 1550: second_match})
    lag = estimate_lag(other, reference)
    assert lag.seconds == pytest.approx(1.5, abs=0.001)
    assert lag.distinctness == pytest.approx(1 / second_match, rel=0.02)
    proposal = propose_offsets(
        [reference, other], [0.0, 9.0], reference_index=0, rebase=False
    )
    assert proposal.qualities[1] == quality
    assert proposal.offsets_sec[1] == pytest.approx(
        9.0 if quality == "none" else 1.5, abs=0.001
    )


def test_recordings_that_cannot_be_compared_are_rejected() -> None:
    with pytest.raises(ValueError, match="no audible change"):
        track(np.zeros(SAMPLE_RATE * 2, dtype=np.float32))
    with pytest.raises(ValueError, match="sample_rate must exceed"):
        build_sound_track(
            np.ones(8000, dtype=np.float32), sample_rate=4000, envelope_rate=100.0
        )
    with pytest.raises(ValueError, match="share one rate"):
        estimate_lag(pulses(10, {5: 1.0}), SoundTrack(50.0, np.zeros(10, np.float32)))
    known = pulses(100, {10: 1.0})
    with pytest.raises(ValueError, match="基準カメラの録画に音声がありません"):
        propose_offsets([None, known], [0, 0], reference_index=0, rebase=False)
    with pytest.raises(ValueError, match="reference_index"):
        propose_offsets([known, known], [0, 0], reference_index=2, rebase=False)
    with pytest.raises(ValueError, match="same cameras"):
        propose_offsets([known, known], [0], reference_index=0, rebase=False)
