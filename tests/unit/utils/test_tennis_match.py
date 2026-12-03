"""Official service rotations and full-match transition constraints."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import pytest

from src.utils.tennis_match import (
    InitialCondition,
    MatchSetup,
    MatchState,
    Player,
    PointLet,
    PointWon,
    Serve,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_rules import (
    ITF_2026,
    ITF_ALTERNATIVE_ENDS,
    JSTA_2021,
    Discipline,
    ScoringRules,
    rule_profile,
)
from src.utils.tennis_scoring import (
    ZERO,
    ScoreCount,
    Side,
    UnverifiedRule,
    advance_point,
)
from src.utils.tennis_service import ServiceState

SOFT = ScoringRules.soft_tennis(9)
HARD = ScoringRules.tennis(3, False, "tie_break")


def _setup(
    rules: ScoringRules,
    discipline: Discipline,
    count: ScoreCount,
    first_players: tuple[int, int] = (0, 0),
) -> MatchSetup:
    return MatchSetup(
        rules, discipline, (InitialCondition(count, "A", 1, first_players),)
    )


def _point(setup: MatchSetup, state: MatchState, winner: Side) -> MatchState:
    [after] = transition(setup, state, PointWon(winner)).states
    return after


def test_initial_hypotheses_keep_score_service_and_end_correlations() -> None:
    setup = MatchSetup(
        SOFT,
        "singles",
        (
            InitialCondition(ScoreCount(), "B"),
            InitialCondition(ScoreCount(games=(0, 1), points=(2, 1)), team_a_end=1),
        ),
    )
    observed = {
        (state.count, point_context(setup, state).server.team, state.team_a_end)
        for state in initial_states(setup)
    }
    assert observed == {
        (ScoreCount(), "B", -1),
        (ScoreCount(), "B", 1),
        (ScoreCount(games=(0, 1), points=(2, 1)), "A", 1),
        (ScoreCount(games=(0, 1), points=(2, 1)), "B", 1),
    }


def test_overlapping_initial_hypotheses_yield_each_state_once() -> None:
    unknown_end = InitialCondition(ScoreCount(), "A")
    known_end = replace(unknown_end, team_a_end=1)
    setup = MatchSetup(SOFT, "singles", (unknown_end, known_end))

    states = initial_states(setup)

    assert len(states) == 2
    assert {state.team_a_end for state in states} == {-1, 1}


def test_profile_version_cannot_be_unknown_or_used_for_different_rules() -> None:
    assert rule_profile("jsta-2021.v1") is JSTA_2021
    assert rule_profile("itf-2026.v1") is ITF_2026
    with pytest.raises(ValueError, match="Unknown competition rules version"):
        rule_profile("jsta-2021.v0")
    with pytest.raises(ValueError, match="registered profile"):
        replace(SOFT, profile=replace(JSTA_2021, service_attempts=1))
    with pytest.raises(ValueError, match="Appendix VIII"):
        ScoringRules(ITF_2026, "game_match", 2, None)


@pytest.mark.parametrize(
    "configure",
    [
        pytest.param(lambda: replace(SOFT, point_scoring="no_ad"), id="no-ad"),
        pytest.param(lambda: replace(SOFT, net_service_let=False), id="no-let"),
        pytest.param(
            lambda: replace(SOFT, standard_set="tie_break"), id="standard-set"
        ),
        pytest.param(lambda: replace(SOFT, final_set="tie_break"), id="final-set"),
        pytest.param(
            lambda: replace(SOFT, match_tie_break_points=7), id="match-tie-break"
        ),
        pytest.param(
            lambda: replace(SOFT, tie_break_end_changes=ITF_ALTERNATIVE_ENDS),
            id="change-of-ends",
        ),
    ],
)
def test_jsta_rejects_itf_scoring_and_service_options(
    configure: Callable[[], ScoringRules],
) -> None:
    with pytest.raises(ValueError, match="JSTA matches"):
        configure()


@pytest.mark.parametrize(("match_games", "games_to_win"), [(1, 1), (11, 6)])
def test_jsta_scoring_rules_reject_unsupported_game_counts(
    match_games: int, games_to_win: int
) -> None:
    with pytest.raises(ValueError, match="three, five, seven or nine"):
        ScoringRules.soft_tennis(match_games)
    with pytest.raises(ValueError, match="three, five, seven or nine"):
        replace(SOFT, games_to_win=games_to_win)


def test_impossible_initial_state_is_rejected_instead_of_replaced() -> None:
    setup = _setup(SOFT, "singles", ScoreCount(points=(1, 1)))
    opening = setup.initial[0]
    with pytest.raises(ValueError, match="Point phase is impossible"):
        initial_states(replace(setup, initial=(replace(opening, point_phase=1),)))
    with pytest.raises(ValueError, match="First player slot"):
        initial_states(
            replace(setup, initial=(replace(opening, first_players=(1, 0)),))
        )
    with pytest.raises(ValueError, match="Service attempt exceeds"):
        initial_states(
            replace(setup, initial=(replace(opening, service=ServiceState(3)),))
        )


@pytest.mark.parametrize(
    ("games", "expected_orders"),
    [
        pytest.param(ZERO, {(0, 0), (1, 0)}, id="a-serving"),
        pytest.param((1, 0), {(0, 0), (0, 1)}, id="b-serving"),
    ],
)
def test_jsta_regular_doubles_only_branches_on_the_serving_players(
    games: tuple[int, int], expected_orders: set[tuple[int, int]]
) -> None:
    setup = MatchSetup(
        SOFT, "doubles", (InitialCondition(ScoreCount(games=games), "A", 1),)
    )

    states = initial_states(setup)

    assert len(states) == 2
    assert {state.first_players for state in states} == expected_orders


@pytest.mark.parametrize(
    ("games", "first_players"),
    [
        pytest.param(ZERO, (0, 1), id="a-serving"),
        pytest.param((1, 0), (1, 0), id="b-serving"),
    ],
)
def test_jsta_regular_doubles_rejects_a_receiving_player_slot(
    games: tuple[int, int], first_players: tuple[int, int]
) -> None:
    setup = _setup(SOFT, "doubles", ScoreCount(games=games), first_players)
    with pytest.raises(ValueError, match="First player slot"):
        initial_states(setup)


@pytest.mark.parametrize(
    ("first_players", "server", "order"),
    [((1, None), "A", (1, 0)), ((None, 1), "B", (0, 1))],
)
def test_jsta_doubles_known_player_prunes_only_incompatible_opening_teams(
    first_players: tuple[int | None, int | None],
    server: Side,
    order: tuple[int, int],
) -> None:
    setup = MatchSetup(
        SOFT, "doubles", (InitialCondition(ScoreCount(), first_players=first_players),)
    )
    states = initial_states(setup)

    assert len(states) == 2
    assert {state.team_a_end for state in states} == {-1, 1}
    assert {point_context(setup, state).server for state in states} == {
        Player(server, 1)
    }
    assert {state.first_players for state in states} == {order}


def test_jsta_doubles_rejects_player_slots_incompatible_with_every_opening_team() -> None:
    setup = MatchSetup(
        SOFT, "doubles", (InitialCondition(ScoreCount(), first_players=(1, 1)),)
    )
    with pytest.raises(ValueError, match="all possible service orders"):
        initial_states(setup)

    compatible = InitialCondition(ScoreCount(), "A", 1, (0, 0))
    [state] = initial_states(replace(setup, initial=(*setup.initial, compatible)))
    assert point_context(setup, state).server == Player("A", 0)
    assert state.team_a_end == 1


def test_meiji_doubles_regular_game_rotates_partners_and_reopens_choice() -> None:
    setup = _setup(SOFT, "doubles", ScoreCount(), (1, 0))
    [state] = initial_states(setup)
    servers = []
    courts = []
    for winner in ("A", "A", "A"):
        context = point_context(setup, state)
        servers.append(context.server)
        courts.append(context.service_court)
        state = _point(setup, state, winner)
    context = point_context(setup, state)
    assert [*servers, context.server] == [Player("A", 1)] * 2 + [Player("A", 0)] * 2
    assert [*courts, context.service_court] == ["right", "left", "right", "left"]

    following = transition(setup, state, PointWon("A"))
    assert following.game_ended and not following.set_ended
    assert {state.count for state in following.states} == {ScoreCount(games=(1, 0))}
    contexts = [point_context(setup, state) for state in following.states]
    assert {context.server for context in contexts} == {Player("B", 0), Player("B", 1)}
    assert {context.court_end for context in contexts} == {1}
    assert {state.end_for("A") for state in following.states} == {-1}


def test_soft_final_game_uses_two_point_blocks_and_switches_ends_at_two_and_six() -> (
    None
):
    setup = _setup(SOFT, "doubles", ScoreCount(games=(4, 4)), (1, 0))
    [state] = initial_states(setup)
    contexts = []
    for winner in ("A", "B") * 4:
        contexts.append(point_context(setup, state))
        state = _point(setup, state, winner)
    assert [c.server for c in contexts] == [
        Player("A", 1),
        Player("A", 1),
        Player("B", 0),
        Player("B", 0),
        Player("A", 0),
        Player("A", 0),
        Player("B", 1),
        Player("B", 1),
    ]
    assert [c.court_end for c in contexts] == [1, 1, 1, 1, -1, -1, -1, -1]
    assert all(c.game == "final_game" for c in contexts)
    assert state.count.points == (4, 4) and state.end_for("A") == 1

    winners: tuple[Side, ...] = ("A", "B", "A", "B", "A", "B", "A")
    for winner in winners:
        state = _point(setup, state, winner)
    assert state.count.points == (8, 7)
    result = transition(setup, state, PointWon("A"))
    assert result.match_ended and result.game_ended
    [after] = result.states
    assert after.count == ScoreCount(games=(5, 4))
    with pytest.raises(ValueError, match="試合終了後"):
        transition(setup, after, Serve("in"))


def test_jsta_singles_alternates_teams_by_game_and_in_final_in_two_point_blocks() -> (
    None
):
    setup = _setup(ScoringRules.soft_tennis(3), "singles", ScoreCount(points=(3, 0)))
    [state] = initial_states(setup)
    state = _point(setup, state, "A")
    assert point_context(setup, state).server == Player("B", 0)
    assert state.end_for("A") == -1
    for _ in range(4):
        state = _point(setup, state, "B")
    assert state.count == ScoreCount(games=(1, 1))
    assert point_context(setup, state).server == Player("A", 0)
    state = _point(setup, state, "A")
    state = _point(setup, state, "B")
    assert point_context(setup, state).server == Player("B", 0)
    assert state.end_for("A") == 1


def test_soft_doubles_canonical_deuce_can_be_either_partners_turn() -> None:
    setup = _setup(SOFT, "doubles", ScoreCount(points=(3, 3)), (1, 0))
    states = initial_states(setup)
    assert {
        (state.point_phase, point_context(setup, state).server) for state in states
    } == {
        (0, Player("A", 1)),
        (2, Player("A", 0)),
    }
    for state in states:
        after = _point(setup, _point(setup, state, "A"), "B")
        assert after.count == state.count
        assert point_context(setup, after).server != point_context(setup, state).server


@pytest.mark.parametrize("discipline", ["singles", "doubles"])
def test_jsta_long_match_scores_sets_and_reports_unverified_boundary(
    discipline: Discipline,
) -> None:
    rules = ScoringRules.soft_tennis(5, best_of_sets=3)
    before = ScoreCount(games=(2, 1), points=(3, 0), sets=ZERO)
    setup = _setup(rules, discipline, before)
    [state] = initial_states(setup)
    assert advance_point(rules, before, "A") == ScoreCount(sets=(1, 0))
    with pytest.raises(
        UnverifiedRule, match="service and ends between sets are unverified"
    ):
        transition(setup, state, PointWon("A"))

    last = _setup(
        rules, discipline, ScoreCount(games=(2, 2), points=(6, 4), sets=(1, 1))
    )
    [state] = initial_states(last)
    result = transition(last, state, PointWon("A"))
    assert result.game_ended and result.set_ended and result.match_ended
    assert result.states[0].count == ScoreCount(sets=(2, 1))


def test_hard_doubles_serves_whole_games_and_can_choose_starting_players_next_set() -> (
    None
):
    setup = _setup(HARD, "doubles", ScoreCount(sets=ZERO), (1, 0))
    [state] = initial_states(setup)
    servers = []
    ends = []
    for winner in ("A", "B", "A", "B"):
        contexts = []
        for _ in range(4):
            contexts.append(point_context(setup, state))
            state = _point(setup, state, winner)
        assert len({c.server for c in contexts}) == 1
        assert [c.service_court for c in contexts] == ["right", "left", "right", "left"]
        servers.append(contexts[0].server)
        ends.append(contexts[0].court_end)
    assert servers == [Player("A", 1), Player("B", 0), Player("A", 0), Player("B", 1)]
    assert ends == [1, 1, -1, -1]

    closing = _setup(
        HARD, "doubles", ScoreCount(games=(5, 2), points=(3, 0), sets=ZERO)
    )
    [state] = initial_states(closing)
    after = transition(closing, state, PointWon("A"))
    assert after.set_ended and not after.match_ended
    assert len(after.states) == 4
    assert {state.end_for("A") for state in after.states} == {1}
    assert {point_context(closing, state).server for state in after.states} == {
        Player("A", 0),
        Player("A", 1),
    }


def test_itf_doubles_tiebreak_continues_order_with_one_opening_point() -> None:
    setup = _setup(HARD, "doubles", ScoreCount(games=(6, 6), sets=ZERO), (0, 1))
    [state] = initial_states(setup)
    servers = []
    ends = []
    for winner in ("A", "B") * 5:
        context = point_context(setup, state)
        servers.append(context.server)
        ends.append(state.end_for("A"))
        state = _point(setup, state, winner)
    assert servers == [
        Player("A", 0),
        Player("B", 1),
        Player("B", 1),
        Player("A", 1),
        Player("A", 1),
        Player("B", 0),
        Player("B", 0),
        Player("A", 0),
        Player("A", 0),
        Player("B", 1),
    ]
    assert ends == [1] * 6 + [-1] * 4
    state = _point(setup, state, "B")
    result = transition(setup, state, PointWon("B"))
    assert result.set_ended and not result.match_ended
    assert {state.count for state in result.states} == {ScoreCount(sets=(0, 1))}
    assert {state.end_for("A") for state in result.states} == {1}
    assert {point_context(setup, state).server.team for state in result.states} == {"B"}


def test_deep_tiebreak_deuce_keeps_individual_and_end_phases() -> None:
    setup = _setup(HARD, "doubles", ScoreCount(games=(6, 6), points=(6, 6), sets=ZERO))
    states = initial_states(setup)
    assert {state.point_phase for state in states} == {0, 4, 8, 12, 16, 20}
    assert {point_context(setup, state).server for state in states} == {
        Player("A", 0),
        Player("A", 1),
    }
    for state in states:
        after = _point(setup, _point(setup, state, "A"), "B")
        assert after.count.points == (7, 7)
        assert point_context(setup, after).server.team == "B"


@pytest.mark.parametrize("discipline,target", [("singles", 7), ("doubles", 10)])
def test_itf_appendix_viii_has_a_single_tie_break_game_match(
    discipline: Discipline,
    target: Literal[7, 10],
) -> None:
    rules = ScoringRules(ITF_2026, "game_match", 1, None, match_tie_break_points=target)
    setup = _setup(rules, discipline, ScoreCount(points=(target - 1, target - 2)))
    [state] = initial_states(setup)
    assert point_context(setup, state).game == "match_tie_break"
    result = transition(setup, state, PointWon("A"))
    assert result.match_ended and result.game_ended and not result.set_ended
    assert result.states[0].count == ScoreCount(games=(1, 0))


def test_deciding_set_tie_break_at_six_all_uses_the_ten_point_target() -> None:
    rules = ScoringRules.tennis(3, False, "final_set_tie_break_10")
    setup = _setup(
        rules, "singles", ScoreCount(games=(6, 6), points=(6, 2), sets=(1, 1))
    )
    [state] = initial_states(setup)
    for _ in range(3):
        state = _point(setup, state, "A")
    result = transition(setup, state, PointWon("A"))
    assert result.match_ended and result.set_ended
    assert result.states[0].count == ScoreCount(sets=(2, 1))


def test_itf_alternative_change_of_ends_is_independent_of_service_turn() -> None:
    rules = replace(HARD, tie_break_end_changes=ITF_ALTERNATIVE_ENDS)
    setup = _setup(rules, "singles", ScoreCount(games=(6, 6), sets=ZERO))
    [state] = initial_states(setup)
    state = _point(setup, state, "A")
    assert state.end_for("A") == -1
    assert point_context(setup, state).server == Player("B", 0)
    for winner in ("B", "A", "B", "A"):
        state = _point(setup, state, winner)
    assert state.end_for("A") == 1
    assert point_context(setup, state).server == Player("B", 0)


def test_no_ad_court_choices_create_distinct_second_serves() -> None:
    setup = _setup(
        ScoringRules.tennis(3, True, "tie_break"),
        "doubles",
        ScoreCount(points=(2, 3), sets=ZERO),
    )
    [state] = initial_states(setup)
    deciding = transition(setup, state, PointWon("A"))
    assert {point_context(setup, state).service_court for state in deciding.states} == {
        "left",
        "right",
    }
    for state in deciding.states:
        [second] = transition(setup, state, Serve("fault")).states
        assert point_context(setup, second) == point_context(setup, state)
        assert transition(setup, second, PointWon("A")).game_ended


@pytest.mark.parametrize("rules", [SOFT, HARD])
def test_service_let_repeats_second_service_and_double_fault_awards_receiver(
    rules: ScoringRules,
) -> None:
    initial = ScoreCount(sets=ZERO if rules.match_format == "set_match" else None)
    setup = _setup(rules, "singles", initial)
    [state] = initial_states(setup)
    [second] = transition(setup, state, Serve("fault")).states
    [let] = transition(setup, second, Serve("net_in")).states
    assert let.service == ServiceState(2, 1)
    assert let.count == initial
    assert point_context(setup, let) == point_context(setup, state)
    result = transition(setup, let, Serve("fault"))
    [after] = result.states
    assert result.point_winner == "B"
    assert after.count == replace(initial, points=(0, 1))
    assert after.service == ServiceState()
    assert point_context(setup, after).service_court == "left"


def test_no_let_plays_net_serves_and_point_let_restarts_at_first_attempt() -> None:
    setup = _setup(
        replace(HARD, net_service_let=False), "singles", ScoreCount(sets=ZERO)
    )
    [state] = initial_states(setup)
    with pytest.raises(ValueError, match="requires live play"):
        transition(setup, state, PointLet())
    [second] = transition(setup, state, Serve("fault")).states
    [live] = transition(setup, second, Serve("net_in")).states
    assert live.service == ServiceState(2, in_play=True)
    with pytest.raises(ValueError, match="while the ball is in play"):
        transition(setup, live, Serve("in"))
    assert transition(setup, live, PointLet()).states == (state,)


def test_rejects_inconsistent_observed_server_end_and_service_court() -> None:
    setup = _setup(SOFT, "doubles", ScoreCount(points=(2, 1)), (0, 0))
    [state] = initial_states(setup)
    with pytest.raises(ValueError, match="service order"):
        transition(setup, state, Serve("in"), observed_server=Player("A", 0))
    with pytest.raises(ValueError, match="change-of-ends"):
        transition(setup, state, Serve("in"), observed_end=-1)
    with pytest.raises(ValueError, match="service court is illegal"):
        transition(setup, state, Serve("in"), observed_service_court="right")
    result = transition(
        setup,
        state,
        Serve("in"),
        observed_server=Player("A", 1),
        observed_end=1,
        observed_service_court="left",
    )
    assert result.states[0].service.in_play
