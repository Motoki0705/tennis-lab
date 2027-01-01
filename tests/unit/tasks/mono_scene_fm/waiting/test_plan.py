import numpy as np
import pytest

from src.tasks.mono_scene_fm.waiting.order import Update, View
from src.tasks.mono_scene_fm.waiting.plan import (
    Case,
    Extra,
    draws,
    given_sizes,
    place,
    stage,
    total,
)
from src.tasks.mono_scene_fm.waiting.windows import sums, usual

GB = 10**9
VIEWS = [View("a", 10, 2 * GB, GB), View("b", 20, 4 * GB, GB)]
# a, b and b mirrored. An update of a takes 2 s, and one of b 3 s. Drawn, 11 s and 21 s.
ORDER = [Update(0, False, 0), Update(1, False, 0), Update(1, True, 0)]
COSTS = dict(
    plain=dict(seconds=1.0, seconds_per_frame=0.1),
    draws=dict(seconds=1.0, seconds_per_frame=1.0),
    unpack_seconds_per_frame=0.0,
    restore_seconds_per_frame=0.0,
)
STORED = [1.0 * GB, 2.0 * GB] * 2  # half of BF16
NOTHING = Extra()


def of_stage(hits=(False, True, False), extra=NOTHING, times=1.0, share=0.0, ahead=8):
    found = stage(
        VIEWS, ORDER, STORED, hits, COSTS, 1000.0, ahead, extra, times, share, 0
    )
    return found[0], found[1].tolist()


def test_a_stage_adds_up_what_its_updates_take():
    # Reads until 1 and 3. Updates from 1 to 3, 6 and 9.
    row, waits = of_stage()
    assert waits == [1, 0, 0]
    assert row["hours"] * 3600 == pytest.approx(9)
    assert row["feature_mb_per_update"] == pytest.approx(1000)
    assert row["found_in_ram"] == dict(updates=1 / 3, bytes=pytest.approx(2 / 5))
    assert row["film_mb_per_update"] == 0


def test_the_rollout_and_the_decoding_make_updates_longer():
    row, _ = of_stage(times=2.0)
    assert row["compute_seconds"] * 3 == pytest.approx(2 * 8)
    # All of BF16 is decoded, wherever the stored bytes come from.
    row, _ = of_stage(extra=Extra(decode=0.5))
    assert row["compute_seconds"] * 3 == pytest.approx(8 + 0.5 * 10)


def test_the_last_stage_reads_the_frames_of_the_updates_that_draw():
    row, waits = of_stage(hits=(True,) * 3, times=2.0, share=1.0)
    # The rollout adds 2, 3 and 3 s to them, as to the others.
    assert row["compute_seconds"] * 3 == pytest.approx(11 + 21 + 21 + 8)
    assert row["film_mb_per_update"] == pytest.approx(1000)
    assert waits == [1, 0, 0]


def test_a_larger_share_draws_what_a_smaller_one_does():
    few = {i for i in range(4000) if draws(i, 0.25)}
    more = {i for i in range(4000) if draws(i, 0.5)}
    assert few < more
    assert len(few) / 4000 == pytest.approx(0.25, abs=0.03)
    assert all(draws(i, 1.0) for i in range(4000))


def test_deeper_reading_takes_the_room_of_examples():
    sizes, indices = [1.0 * GB] * 40, list(range(40))
    filled, hits, ahead = place(Case("m", "fixed", 30, 1.0), indices, sizes)
    assert (filled / GB, sum(hits), ahead) == (30, 30, 8)
    filled, hits, ahead = place(Case("m", "fixed, 32 ahead", 30, 1.0), indices, sizes)
    assert (filled / GB, sum(hits), ahead) == (6, 6, 32)
    # Nothing is read, so no buffer is needed.
    assert place(Case("m", "fixed, 32 ahead", 40, 1.0), indices, sizes)[2] == 8


def test_the_total_and_the_way_back_to_bf16():
    def row(convert, fill, fm, rollout, visual):
        stages = {"fm": fm, "rollout x1.5": rollout, "visual x1.5 0.5": visual}
        return dict(
            convert_hours=convert,
            fill_hours=fill,
            stages={name: dict(hours=hours) for name, hours in stages.items()},
        )

    small, whole = row(5, 0.5, 2, 3, 4), row(0, 0.6, 8, 8, 4.5)
    assert total(whole, 1.5, 0.5) == pytest.approx(21.1)
    assert total(small, 1.5, 0.5) == pytest.approx(14.5)
    assert total(small, 1.5, 0.5, runs=5) == pytest.approx(10.5)
    assert total(small, 1.5, 0.5, runs=5, back=whole) == pytest.approx(11.6)


def test_real_sizes_take_the_place_of_bits(tmp_path):
    path = tmp_path / "sizes.csv"
    text = "name,mirrored,bytes\nb,1,4\na,0,1\na,1,2\nb,0,3\n"
    path.write_text(text)
    assert given_sizes(path, VIEWS) == [1, 3, 2, 4]
    path.write_text(text.replace("b,0,3\n", ""))
    with pytest.raises(ValueError, match="not the 4 files"):
        given_sizes(path, VIEWS)


def test_windows():
    assert sums(np.array([1.0, 2, 3, 4]), 2).tolist() == [3, 5, 7]
    # The mean is 2, and that of the values from the third one on is 2 too.
    assert usual([np.array([0.0, 0, 1, 3, 4, 4])], 2) == 2
