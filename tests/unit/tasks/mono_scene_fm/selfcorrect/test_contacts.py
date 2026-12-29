"""What the losses take from the table of the contacts, in one view."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.redraw.flip import flip_labels
from src.tasks.mono_scene_fm.selfcorrect.contacts import (
    BOUNCE,
    NET,
    RATE,
    SHOT,
    Targets,
    as_seen,
    of_view,
)
from tests.support.tasks.mono_scene_fm.rally import (
    FIRST,
    FRAMES,
    KNOWN,
    RETURN,
    SECOND,
    SERVE,
    clip,
    clock,
    known,
    path,
    rally,
    settings,
    shot,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU

TIME = clock()
ALL = (0, 1, 2, 3)


def targets(table=None, e=None, who=ALL, **changes) -> Targets:
    events, physics = settings()
    events = events.model_copy(update=changes)
    return of_view(known(table), e or rally(), who, events, physics, CPU)


def test_the_heat_is_a_gaussian_in_seconds_and_unknown_times_count_nothing():
    found, sigma = targets(), settings()[0].sigma
    for kind, contacts in ((SHOT, (SERVE, RETURN)), (BOUNCE, (FIRST, SECOND))):
        apart = np.min([np.abs(TIME - c) for c in contacts], 0) / RATE
        sure = (KNOWN[0] <= TIME) & (KNOWN[1] >= TIME)
        expected = np.where(sure, np.exp(-0.5 * (apart / sigma) ** 2), 0)
        np.testing.assert_allclose(found.heat[:, kind], expected, atol=1e-6)
        assert ((found.heat_weight[:, kind] > 0).numpy() == sure).all()
    # A contact weighs ten times a time without one, and a known time without any net
    # contact is an example of that.
    assert found.heat_weight[:, SHOT].max() == pytest.approx(10, abs=0.3)
    assert not found.heat[:, NET].any() and found.heat_weight[:, NET].max() == 1

    table = clip()
    table["known"]["net"] = []
    assert not targets(table).heat_weight[:, NET].any()
    # A contact outside of what is known is no target either.
    table["known"]["shot"] = [[KNOWN[0], RETURN - 10]]
    found = targets(table)
    assert not found.heat[TIME > RETURN - 10, SHOT].any()
    assert found.heat[:, SHOT].max() > 0.9


def test_the_time_until_a_contact_is_positive_before_it():
    found = targets()
    near = found.until_weight[:, BOUNCE] > 0
    expected = np.abs(TIME[:, None] - [FIRST, SECOND]).min(1) / RATE <= 0.3
    # What is known ends 20 frames after the last bounce. In the second half of these
    # another one may follow that is nearer.
    expected &= TIME <= SECOND + 10
    assert (near.numpy() == expected).all()
    before = near.numpy() & (TIME < FIRST)
    np.testing.assert_allclose(
        found.until[before, BOUNCE], (FIRST - TIME[before]) / RATE, atol=1e-6
    )
    after = near.numpy() & (TIME > FIRST) & (TIME < FIRST + 20)
    assert after.any() and (found.until[after, BOUNCE] < 0).all()
    assert not found.until_weight[:, NET].any()

    # Known until shortly after the bounce: a later one may be nearer to these times.
    table = clip()
    table["known"]["bounce"] = [[FIRST - 30, FIRST + 4]]
    used = TIME[targets(table).until_weight[:, BOUNCE].numpy() > 0]
    assert used.max() <= FIRST + 2 and used.min() < FIRST - 14


@pytest.mark.parametrize("sides", [1, 2])
@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("half_turn", [False, True])
def test_a_hitter_stays_the_same_player_in_every_view(sides, flipped, half_turn):
    """The labels are turned and mirrored by the code that makes the training views."""
    slots = (0, 1, 2, 3) if sides == 2 else (0, 2)
    # The player of slot i of cam0 stands at x = i + 1.
    here: np.ndarray = np.zeros((1, 4, 3), np.float32)
    here[0, list(slots), 0] = [i + 1 for i in slots]
    if half_turn:  # the order of the people is reversed, and so are the axes
        here[:, list(slots)] = here[:, list(reversed(slots))]
        here[..., :2] *= -1
    if flipped:
        here = flip_labels(dict(player_position=here), sides)["player_position"]

    def seen(**changes):
        table = clip() | dict(events=[shot("a", 30.0, **changes)])
        view = as_seen(
            table, half_turn=half_turn, flipped=flipped, players_per_side=sides
        )
        return view.contacts[0]

    for hitter in slots:
        side = "near" if hitter < 2 else "far"
        found = seen(hitter=hitter, side=side, hand="left")
        assert [abs(here[0, i, 0]) for i in found.who] == [hitter + 1]
        # A mirror makes a left hand a right one. Walking around the net does not.
        assert found.hands == ((False, True) if flipped else (True, False))
        partners = seen(hitter=None, side=side, hitter_state="side_only")
        people = {abs(here[0, i, 0]) for i in partners.who}
        assert people == {i + 1 for i in slots if (i < 2) == (hitter < 2)}
    assert seen(hitter=None, side=None, hitter_state="unknown").who == ()
    assert seen(hand="unknown").hands == seen(hand="both").hands == (True, True)
    with pytest.raises(ValueError, match="unknown state"):
        seen(hitter_state="perhaps")


def test_no_difference_crosses_a_contact_or_a_gap():
    e = rally()
    weight = e.teacher["ball_weight"].copy()
    lost = 20
    assert weight[lost] == 1 and RETURN > TIME[lost] > SERVE
    weight[lost] = 0
    e = replace(e, teacher=e.teacher | dict(ball_weight=weight))
    found, physics = targets(e=e), settings()[1]
    flights = [(SERVE, FIRST), (FIRST, RETURN), (RETURN, SECOND)]
    clear = physics.clear * RATE

    def free(*frames: int) -> bool:
        """All inside one flight, clear of its ends, and with a ball."""
        if not all(0 <= i < FRAMES and weight[i] for i in frames):
            return False
        return any(
            all(a + clear <= TIME[i] <= b - clear for i in frames) for a, b in flights
        )

    for lag, row in zip(physics.lags, found.move, strict=True):
        assert row.tolist() == [float(free(i, i + lag)) for i in range(FRAMES)]
    w = physics.stride
    assert found.bent.tolist() == [float(free(i - w, i, i + w)) for i in range(FRAMES)]
    assert found.bent.sum() > 40 and found.move.sum() > 90

    # Where a contact may be missing there is no flight, whatever the ball does.
    table = clip() | dict(flights=[[SERVE, FIRST]])
    found = targets(table)
    late = torch.tensor(TIME > FIRST)
    assert not found.move[:, late].any() and not found.bent[late].any()
    assert found.sides.tolist() == [[False, True], [True, False]] + [[False] * 2] * 2


def test_a_side_needs_enough_frames_of_the_ball_and_none_from_beyond():
    found = targets()
    # Nothing is known of a flight before the serve, nor after the last bounce.
    assert found.sides.tolist() == [
        [False, True],
        [True, True],
        [True, True],
        [True, False],
    ]
    for e, at in enumerate((SERVE, FIRST, RETURN, SECOND)):
        for side, sign in enumerate((-1, 1)):
            used = found.fit[e, side].any(0).numpy()
            apart = sign * (TIME[used] - at) / RATE
            assert (apart > 0).all() and (apart <= 0.1701).all()
    e = rally()
    weight = e.teacher["ball_weight"].copy()
    weight[(TIME > FIRST) & (TIME < FIRST + 7)] = 0  # two are left within the window
    hidden = targets(e=replace(e, teacher=e.teacher | dict(ball_weight=weight)))
    assert hidden.sides[1].tolist() == [True, False]


def test_a_reach_needs_one_hitter_with_a_body_and_a_flight():
    found = targets()
    assert found.reach_at.tolist() == [0, 2] and found.reach_who.tolist() == [1, 2]
    assert found.reach_hands.tolist() == [[False, True], [True, False]]
    # The serve has a flight on one side only.
    assert found.reach_weight.tolist() == [0.5, 1.0]
    # The wrist is taken at the time of the contact, between two frames.
    np.testing.assert_allclose(found.reach_wrist @ TIME, [SERVE, RETURN], atol=1e-4)
    assert (found.reach_wrist > 0).sum(1).tolist() == [2, 2]
    counts = found.counts()
    assert counts["reaches"] == 2 and counts["reaches_from_one_side"] == 1
    assert counts["shots"] == 2 and counts["bounces_from_both_sides"] == 1

    table = clip()
    table["events"][0] |= dict(hitter=None, hitter_state="side_only")
    found = targets(table)
    assert found.reach_at.tolist() == [2]
    assert found.hit_who.tolist() == [
        [True, True, False, False],
        [False, False, True, False],
    ]
    table["events"][0] |= dict(side=None, hitter_state="unknown")
    found = targets(table)
    # It is still a shot, but nobody's.
    assert len(found.hit_who) == 1 and found.heat[10, SHOT] > 0.9

    e = rally()
    posed = e.teacher["player_weight"].copy()
    posed[int(np.searchsorted(TIME, RETURN)), 2] = 0
    found = targets(e=replace(e, teacher=e.teacher | dict(player_weight=posed)))
    assert found.reach_at.tolist() == [0] and len(found.hit_who) == 2


def test_players_are_counted_without_the_empty_slots():
    table = clip()
    table["events"] = [shot("a", RETURN, side="far", hitter=2)]
    found = of_view(known(table, 1), rally(), (0, 2), *settings(), CPU)
    assert found.hit_who.tolist() == [[False, True]] and found.reach_who.tolist() == [1]
    with pytest.raises(ValueError, match="empty slots"):
        of_view(known(clip()), rally(), (0, 2), *settings(), CPU)


def test_a_clip_without_any_contact():
    table = dict(known=dict(shot=[KNOWN], bounce=[], net=[]), events=[], flights=[])
    found = targets(table)
    assert found.fit.shape == (0, 2, 2, FRAMES) and found.hit_times.shape == (0, FRAMES)
    counts = found.counts()
    # Only that there was no shot is known.
    assert counts.pop("heat_times") == ((KNOWN[0] <= TIME) & (KNOWN[1] >= TIME)).sum()
    assert counts.pop("play_times") > 0 and not any(counts.values())


def test_the_rally_of_these_tests_touches_the_ground_when_it_says():
    at = path(np.array([SERVE, FIRST, SECOND]))
    np.testing.assert_allclose(at[1:, 2], 0.033, atol=1e-4)
    assert path(TIME)[(TIME >= SERVE) & (TIME <= SECOND), 2].min() > 0.03
