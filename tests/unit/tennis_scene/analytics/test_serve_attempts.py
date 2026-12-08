import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.identity.serves import ServeEvent, derive_serve_attempts
from src.tennis_scene.analytics.ingest.supplement import ManualServe
from src.tennis_scene.analytics.outcome_gt.vocabulary import ServeResult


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


def test_let_with_unclassified_contact_and_net_fault_holds_the_restart() -> None:
    events = [
        _serve(5),
        _event(8, "service_let"),
        ServeEvent(12, "e12", 12, "unknown", "unknown", "certain", 0),
        _event(15, "net_fault"),
        _serve(20),
        _event(23, "bounce"),
        _event(29, "groundstroke_backhand", 1),
    ]
    first, restart = derive_serve_attempts(
        events,
        np.ones(50, dtype=np.bool_),
        known_start_frame=0,
        receiver_won=True,
        terminal_cause="unknown",
    )
    assert (first["serve_number"], first["replay_index"], first["result"]) == (
        1,
        0,
        "let",
    )
    assert (restart["serve_number"], restart["replay_index"], restart["result"]) == (
        None,
        None,
        "in",
    )
    assert restart["evidence_json"]["restart_interrupting_ball_event_ids"] == [12, 15]


def test_let_with_only_the_dead_ball_bounce_keeps_the_number_and_replay() -> None:
    first, restart = derive_serve_attempts(
        [
            _serve(5),
            _event(8, "service_let"),
            _event(12, "bounce"),
            _serve(20),
            _event(23, "bounce"),
            _event(29, "groundstroke_backhand", 1),
        ],
        np.ones(50, dtype=np.bool_),
        known_start_frame=0,
        receiver_won=True,
        terminal_cause="unknown",
    )
    assert (first["serve_number"], first["replay_index"], first["result"]) == (
        1,
        0,
        "let",
    )
    assert (restart["serve_number"], restart["replay_index"], restart["result"]) == (
        1,
        1,
        "in",
    )


def test_linked_manual_first_fault_can_supply_the_number_for_an_observed_return() -> (
    None
):
    first, second = derive_serve_attempts(
        [
            _serve(5),
            _event(8, "bounce"),
            _serve(20),
            _event(23, "bounce"),
            _event(29, "groundstroke_backhand", 1),
        ],
        np.ones(50, dtype=np.bool_),
        known_start_frame=None,
        receiver_won=True,
        terminal_cause="unknown",
        reviews={
            5: ManualServe(
                serve_number=1,
                replay_index=0,
                result="fault",
                source_event_id="e5",
                fault_cause=None,
            )
        },
    )
    assert first["result"] == "unknown"  # The derived row does not assert a annotated fault.
    assert (second["serve_number"], second["replay_index"], second["result"]) == (
        2,
        0,
        "in",
    )
    assert second["evidence_json"]["number_reason"] == "manual_serve_transition"


@pytest.mark.parametrize(
    ("number", "result", "next_number", "next_replay", "next_status", "legal"),
    [
        pytest.param(1, "fault", 2, 0, "certain", True, id="first-fault"),
        pytest.param(2, "let", 2, 1, "certain", True, id="second-let"),
        pytest.param(2, "let", 2, 0, "certain", False, id="wrong-replay"),
        pytest.param(2, "fault", None, None, "probable", False, id="second-fault"),
    ],
)
def test_observed_numbering_checks_the_service_transition(
    number: int,
    result: ServeResult,
    next_number: int | None,
    next_replay: int | None,
    next_status: str,
    legal: bool,
) -> None:
    first, second = derive_serve_attempts(
        [
            _serve(5),
            _event(7, "net_fault" if result == "fault" else "service_let"),
            _serve(12, next_status),
            _event(14, "bounce"),
            _event(16, "groundstroke_backhand", 1),
        ],
        np.ones(30, dtype=np.bool_),
        known_start_frame=None,
        receiver_won=False,
        terminal_cause="unknown",
        reviews={
            5: ManualServe(
                source_event_id="e5", serve_number=number, replay_index=0,
                result=result, fault_cause=None,
            ),
            12: ManualServe(
                source_event_id="e12", serve_number=next_number, replay_index=next_replay,
                result="in", fault_cause=None,
            ),
        },
    )
    if legal:
        assert [
            (row["serve_number"], row["replay_index"], row["result"])
            for row in (first, second)
        ] == [(number, 0, result), (next_number, next_replay, "in")]
    else:
        for row in (first, second):
            assert (row["serve_number"], row["result"]) == (None, "unknown")
            assert row["evidence_json"]["point_context_reason"] == (
                "contradictory_serve_sequence"
            )
