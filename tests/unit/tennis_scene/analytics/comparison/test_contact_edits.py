from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.comparison.contact_alignment import (
    AlignedContact,
    Contact,
    align_contact_hypotheses,
)
from src.tennis_scene.analytics.comparison.contact_edits import (
    add_contacts,
    check_edited_contacts,
    delete_contacts,
    select_contact_deletions,
    shift_contacts,
)
from src.tennis_scene.analytics.point_outcome.auto_point import replay_contacts
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SERVE,
    ace_arrays,
)


def _observation() -> ObservationClip:
    return ObservationClip("video_000/clip_000", FRAMES, FPS, "b" * 64, ace_arrays())


def _row(contact: Contact, selected: int | None) -> AlignedContact:
    frame, kind = contact
    return AlignedContact(
        frame,
        kind,
        selected,
        "no_observed_support" if selected is None else None,
        "a" * 64,
    )


def test_e1_rounds_over_the_stage_and_shares_the_deletion_order() -> None:
    # Each clip would round to zero on its own at 1% and 2%.
    rows = {
        ordinal: tuple(_row((frame, "shot"), None) for frame in range(count))
        for ordinal, count in reversed(list(enumerate([9] * 57 + [8])))
    }

    def rng(ordinal: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([42, ordinal, 5, 0]))

    selections = [
        select_contact_deletions(rows, level, rng) for level in (0.01, 0.02, 0.05, 0.1)
    ]
    assert [sum(map(len, selected.values())) for selected in selections] == [
        5,
        10,
        26,
        52,
    ]
    for low, high in zip(selections, selections[1:], strict=False):
        assert all(low[ordinal] <= high[ordinal] for ordinal in rows)
    assert selections[0] == select_contact_deletions(
        dict(sorted(rows.items())), 0.01, rng
    )


def test_e1_deleting_a_held_contact_does_not_change_replay() -> None:
    observed = _observation()
    held: Contact = (65, "bounce")
    rows = align_contact_hypotheses(observed, [held, (LANDING + 2, "bounce")])
    control = delete_contacts(rows, frozenset())
    changed = delete_contacts(rows, {held})

    assert changed.edits[0].previously_supported is False
    assert changed.edits[0].original == held
    assert replay_contacts(observed, control.selection) == replay_contacts(
        observed, changed.selection
    )
    supported = delete_contacts(rows, {(LANDING + 2, "bounce")})
    assert supported.selection == ()
    assert supported.edits[0].before == (LANDING, "bounce")


def test_e2_excludes_original_and_selected_frames_and_shares_candidate_prefix() -> None:
    rows = (
        _row((10, "bounce"), 12),
        _row((20, "shot"), None),
        _row((25, "net"), 25),
        _row((29, "bounce"), 29),
    )
    coverage: NDArray[np.bool_] = np.zeros(36, dtype=np.bool_)
    coverage[[8, 10, 14, 15, 17, 18, 20, 22, 23, 25, 27, 29, 31]] = True
    mild = add_contacts(rows, coverage, 0.2, np.random.default_rng(42))
    severe = add_contacts(rows, coverage, 0.5, np.random.default_rng(42))
    exhausted = add_contacts(rows, coverage, 1.0, np.random.default_rng(42))

    assert mild.edits == severe.edits[:1]
    assert severe.edits == exhausted.edits
    assert exhausted.requested == 4
    assert set(severe.selection) - {(12, "bounce"), (25, "net"), (29, "bounce")} == {
        row.after for row in severe.edits
    }
    assert {row.after[0] for row in severe.edits if row.after is not None} == {15, 17}


def test_e4_uses_a_fixed_window_and_leaves_a_same_kind_collision_in_place() -> None:
    rows = (
        _row((3, "shot"), 3),
        _row((10, "shot"), 10),
        _row((11, "shot"), 11),
        _row((20, "net"), 20),
    )
    coverage: NDArray[np.bool_] = np.ones(36, dtype=np.bool_)
    coverage[24] = False
    # Seed 15 gives a positive sign to the hypothesis at frame 10.
    mild = shift_contacts(rows, coverage, 1, np.random.default_rng(15))
    severe = shift_contacts(rows, coverage, 5, np.random.default_rng(15))

    assert [row.action for row in mild.edits] == [
        "outside_window",
        "collision",
        "shifted",
        "outside_window",
    ]
    assert [row.action for row in severe.edits] == [
        "outside_window",
        "shifted",
        "shifted",
        "outside_window",
    ]
    assert mild.edits[1].after == (11, "shot")
    assert (10, "shot") in mild.selection
    assert severe.edits[1].after == (15, "shot")


@pytest.mark.parametrize("missing", [False, True])
def test_e4_checks_the_destination_of_a_held_contact_once(missing: bool) -> None:
    observed = _observation()
    if missing:
        observed.arrays["ball_3d_valid"][LANDING] = False
    [held] = align_contact_hypotheses(observed, [(LANDING - 5, "bounce")])
    assert held.selected_frame is None
    edited = shift_contacts(
        (held,), np.ones(FRAMES, dtype=np.bool_), 5, np.random.default_rng(0)
    )
    selection, [row] = check_edited_contacts(observed, edited)

    assert edited.edits[0].previously_supported is False
    assert edited.edits[0].before == (LANDING - 5, "bounce")
    assert edited.edits[0].after == (LANDING, "bounce")
    assert row.contact.frame == LANDING
    assert selection == (() if missing else ((LANDING, "bounce"),))
    assert row.statistical_eligible is not missing
    if missing:
        assert row.evidence["flags"] == ["spans_ball_gap"]


def test_e2_retains_the_rejection_evidence_of_an_airborne_bounce() -> None:
    observed = _observation()
    coverage: NDArray[np.bool_] = np.zeros(FRAMES, dtype=np.bool_)
    coverage[[SERVE, LANDING, 60]] = True
    rows = align_contact_hypotheses(observed, [(SERVE, "shot"), (LANDING, "bounce")])
    edited = add_contacts(rows, coverage, 0.3, np.random.default_rng(1))
    assert edited.edits[0].after == (60, "bounce")

    selection, checked = check_edited_contacts(observed, edited)
    rejected = next(row for row in checked if row.contact.frame == 60)
    assert selection == ((SERVE, "shot"), (LANDING, "bounce"))
    assert not rejected.statistical_eligible
    assert "contact_kind_unsupported" in rejected.evidence["flags"]
