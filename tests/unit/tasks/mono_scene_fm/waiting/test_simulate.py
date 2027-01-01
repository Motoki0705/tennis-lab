"""Small cases whose times can be followed by hand."""

import pytest

from src.tasks.mono_scene_fm.waiting.simulate import (
    Need,
    Wait,
    farthest,
    fixed,
    simulate,
)


def features(waits):
    return [wait.features for wait in waits]


def test_reads_go_on_while_the_updates_compute():
    # Read until 2, 4, and, as its buffer is free at 2, until 6.
    assert features(simulate([Need(1, read=2)] * 3, ahead=2)) == [2, 1, 1]
    # 2 to 5, 5 to 8: nothing is late any more.
    assert features(simulate([Need(3, read=2)] * 3, ahead=2)) == [2, 0, 0]


def test_more_buffers_use_a_long_update_for_more_reads():
    needs = [Need(8, read=1), *[Need(0.5, read=2)] * 4]
    # With 2 buffers, only two more reads end before the long update does, at 9. The next
    # one takes from 9 to 11, and its update could begin at 10. The last one ends at 13.
    assert features(simulate(needs, ahead=2)) == [1, 0, 0, 1, 1.5]
    assert features(simulate(needs, ahead=5)) == [1, 0, 0, 0, 0]


def test_an_update_from_ram_waits_for_no_read():
    assert features(simulate([Need(1), Need(1, read=5), Need(1)])) == [0, 4, 0]


def test_the_copy_runs_beside_an_update_only_if_the_read_is_over():
    early = [Need(3, read=1, beside=0.5), Need(1, read=1, beside=0.5)]
    # The first update begins at 1.5, when the second read is not over. So its copy comes
    # after the update, at 4.5.
    assert features(simulate(early)) == [1.5, 0.5]
    # Here the grid is in RAM, and its copy begins together with the first update.
    assert features(simulate([Need(3), Need(1, beside=0.5)])) == [0, 0]
    assert features(simulate([Need(0.2), Need(1, beside=0.5)])) == [0, 0.3]


def test_frames_are_read_before_features():
    # Frames until 1, and features from 1 to 5.
    both = [Need(1, read=4, film=1, unpack=0.5, restore=0.25)]
    assert simulate(both) == [Wait(5, 0.25)]
    # The third film begins when a slot is free, at 1, and the read of features that was
    # to end at 4 rests for it.
    needs = [Need(1, film=0.5), Need(1, film=0.5), Need(1, read=3, film=1)]
    assert simulate(needs) == [Wait(0, 0.5), Wait(0, 0), Wait(2.5, 0)]


def test_latency_does_not_keep_the_disk_busy():
    assert features(simulate([Need(0, read=1)] * 3, latency=0.5)) == [1.5, 1, 1]


def test_the_largest_stay_until_one_does_not_fit():
    assert fixed([5, 9, 2, 9], 24) == {1, 3, 0}
    # 2 would fit, but the run stops at 5.
    assert fixed([5, 9, 2, 9], 21) == {1, 3}
    assert fixed([5, 9, 2, 9], 8) == set()


def test_what_is_needed_last_leaves_first():
    begin, hits = farthest([0, 1, 2, 0, 1, 2], [1, 1, 1], 2)
    assert (begin, hits) == ({0, 1}, [True, True, False, True, True, False])
    # 1 is not needed again, so 2 takes its place.
    assert farthest([0, 1, 2, 0, 2], [1, 1, 1], 2)[1] == [True, True, False, True, True]
    # All fit.
    assert farthest([2, 1, 2], [1, 3, 1], 5) == ({1, 2}, [True] * 3)


@pytest.mark.parametrize("room", [0, 3, 7, 12])
def test_never_more_than_the_room(room):
    order, sizes = [0, 1, 2, 3, 1, 0, 3, 2, 2, 0, 1, 3], [4, 1, 3, 2]
    begin, hits = farthest(order, sizes, room)
    assert sum(sizes[i] for i in begin) <= room
    assert all(hits) == (room >= sum(sizes))
    assert any(hits) == (room > 0)
