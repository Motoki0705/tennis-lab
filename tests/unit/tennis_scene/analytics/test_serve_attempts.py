import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.identity.serves import ServeEvent, derive_serve_attempts


def _serve(frame: int, status: str = "certain") -> ServeEvent:
    return ServeEvent(frame, f"e{frame}", frame, "shot", "serve_overhead", status, -1)


def _event(frame: int, subtype: str, side: int = 0) -> ServeEvent:
    kind = {"bounce": "bounce", "groundstroke_backhand": "shot"}.get(subtype, "net")
    return ServeEvent(frame, f"e{frame}", frame, kind, subtype, "certain", side)


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        (
            [
                _serve(5),
                _event(7, "net_fault"),
                _serve(12),
                _event(14, "bounce"),
                _event(16, "groundstroke_backhand", 1),
                _event(21, "net_fault"),
            ],
            [(1, 0, "fault"), (2, 0, "in")],
        ),
        (
            [_serve(5), _event(7, "net_fault"), _serve(12), _event(14, "net_fault")],
            [(1, 0, "fault"), (2, 0, "fault")],
        ),
        (
            [
                _serve(5),
                _event(7, "service_let"),
                _serve(12),
                _event(14, "service_let"),
                _serve(19),
                _event(21, "bounce"),
                _event(25, "groundstroke_backhand", 1),
            ],
            [(1, 0, "let"), (1, 1, "let"), (1, 2, "in")],
        ),
    ],
)
def test_explicit_sequences_keep_result_and_replay_order(
    events: list[ServeEvent],
    expected: list[tuple[int, int, str]],
) -> None:
    rows = derive_serve_attempts(
        events,
        np.ones(30, dtype=np.bool_),
        known_start_frame=0,
        receiver_won=True,
        terminal_cause="unknown",
    )
    assert [
        (row["serve_number"], row["replay_index"], row["result"]) for row in rows
    ] == expected
    assert rows[0]["evidence_json"]["evidence_ball_event_ids"] == [5, 7]
    assert rows[0]["fault_cause"] == (
        "net_fault" if expected[0][2] == "fault" else None
    )


def test_unknown_opening_tail_and_gap_are_retained() -> None:
    coverage: NDArray[np.bool_] = np.ones(30, dtype=np.bool_)
    coverage[13] = False
    rows = derive_serve_attempts(
        [
            _serve(5),
            _event(7, "service_let"),
            _serve(12),
            _event(14, "bounce"),
            _event(19, "groundstroke_backhand", 1),
        ],
        coverage,
        known_start_frame=None,
        receiver_won=False,
        terminal_cause="unknown",
    )
    assert [
        (row["serve_number"], row["replay_index"], row["result"]) for row in rows
    ] == [
        (None, None, "let"),
        (None, None, "unknown"),
    ]
    assert rows[-1]["evidence_json"]["result_reason"] == "outcome_gap_or_uncertain"
    (tail,) = derive_serve_attempts(
        [_serve(5), _event(7, "bounce")],
        coverage,
        known_start_frame=None,
        receiver_won=False,
        terminal_cause="unknown",
    )
    assert (
        tail["serve_number"],
        tail["result"],
        tail["evidence_json"]["result_reason"],
    ) == (
        None,
        "unknown",
        "outcome_not_annotated",
    )


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        (
            [_serve(5), _event(7, "net_fault"), _serve(12), _event(14, "net_fault")],
            "serve_conflicts_with_confirmed_point",
        ),
        (
            [_event(3, "groundstroke_backhand", 1), _serve(5), _event(7, "net_fault")],
            "serve_after_live_play",
        ),
    ],
)
def test_conflicting_point_context_withholds_derived_attempts(
    events: list[ServeEvent], reason: str
) -> None:
    rows = derive_serve_attempts(
        events,
        np.ones(30, dtype=np.bool_),
        known_start_frame=None,
        receiver_won=False,
        terminal_cause="unknown",
    )
    assert all(
        row["serve_number"] is None and row["result"] == "unknown" for row in rows
    )
    assert {row["evidence_json"]["result_reason"] for row in rows} == {reason}
