from pathlib import Path

import numpy as np
import pytest
from evaluate import RuleDecisions, score_decisions
from replay_inputs import ServeSpan, load_track, select_clips, serve_spans

from src.tennis_scene.analytics.ingest.v4_reader import V4Event
from src.utils.checksum import dual_sha256


def test_decisions_count_incorrect_and_unpaired_predictions_as_false_confirmations() -> (
    None
):
    score = score_decisions(
        [1, 2, None, 2],
        [2, 2, 1, 2, None],
        {0: 0, 1: 1, 2: 2, 3: 4},
    )
    assert score == RuleDecisions(
        references=3, decided=4, correct=1, false_confirmed=2, unverifiable=1
    )
    assert score.record()["false_confirmed_rate"] == pytest.approx(2 / 3)


def test_selection_never_uses_holdout_times_and_requires_the_fixed_inventory() -> None:
    assignments = {
        f"{split}_{i}": split
        for split, count in (("train", 47), ("val", 11), ("test", 11))
        for i in range(count)
    }
    timeline = []
    for key, split in assignments.items():
        offset = int(key.split("_")[1])
        row: dict[str, str | int] = {"clip_id": key, "split": split}
        if split != "test":
            left = 150 + offset if offset < (10 if split == "train" else 1) else 460
            row.update(global_start_sec=left, global_end_sec=left + 1)
        timeline.append(row)
    assert len(select_clips(assignments, timeline, pilot=False)) == 58
    pilot = select_clips(assignments, timeline, pilot=True)
    assert [row["split"] for row in pilot].count("train") == 10
    assert [row["split"] for row in pilot].count("val") == 1
    with pytest.raises(ValueError, match="splits disagree"):
        select_clips(assignments, timeline[:-1], pilot=True)


def test_serve_spans_stop_at_the_next_shot_and_the_terminal_frame() -> None:
    def event(
        frame: int, kind: str, subtype: str, side: int, *, in_point: bool = True
    ) -> V4Event:
        return V4Event(
            str(frame),
            frame,
            kind,
            subtype,
            "certain",
            0,
            side,
            True,
            in_point,
            None,
            {},
        )

    events = (
        event(3, "shot", "serve_overhead", 1),
        event(7, "bounce", "bounce", 0),
        event(9, "shot", "shot", -1),
        event(15, "shot", "serve_overhead", 1),
        event(17, "bounce", "bounce", 0, in_point=False),
        event(18, "shot", "serve_underhand", -1),
        event(20, "bounce", "bounce", 0),
        event(24, "shot", "shot", 1),
    )
    # A subsequent serve can end a flight but cannot count as its return.
    assert serve_spans(events, ("3", "15", "18"), 21) == (
        ServeSpan(3, 7, 9),
        ServeSpan(15, None, None),
        ServeSpan(18, 20, None),
    )


def test_track_reader_requires_an_observed_mask_and_continuous_clock(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "ball.npz"
    arrays = {
        "positions": np.zeros((3, 3), np.float32),
        "valid": np.ones(3, bool),
        "fps": np.array(2.0),
        "chunk_starts": np.array([0, 2]),
    }
    times = np.array([8.0, 8.5, 9.0])
    observed = np.array([True, False, True])
    np.savez(archive, **arrays, times=times)
    with pytest.raises(ValueError, match="observed mask"):
        load_track(archive, dual_sha256(archive))
    np.savez(archive, **arrays, times=times + [0, 0, 0.1], observed=observed)
    with pytest.raises(ValueError, match="common integer frame clock"):
        load_track(archive, dual_sha256(archive))
    np.savez(archive, **arrays, times=times, observed=observed)
    left, right = load_track(archive, dual_sha256(archive))
    assert (left.start_sec, left.end_sec, right.start_sec, right.end_sec) == (
        8.0,
        9.0,
        9.0,
        9.5,
    )
    np.testing.assert_array_equal(left.samples.observed, [True, False])
    np.testing.assert_array_equal(left.samples.available, [True, True])
