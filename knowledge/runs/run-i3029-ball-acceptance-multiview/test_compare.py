from compare import selection


def condition(
    terminal: int, winner: int, rate: float | None, continuous: float = 0.0
) -> dict:
    return {
        "train_val": {
            "rules": {
                "terminal_cause": {"correct": terminal},
                "winner_team": {"correct": winner},
                "terminal_and_winner": {
                    "correct": terminal + winner,
                    "false_confirmed_rate": rate,
                },
                "attempts": {"matched": 2},
            },
            "serve_continuity": {"landing": {"continuous_rate": continuous}},
        },
    }


def test_selection_checks_both_outcomes_and_pooled_false_confirmation() -> None:
    bound = 1 / 54
    options = {
        "baseline": condition(0, 0, None),
        "annotation_ball": condition(26, 27, bound),
        "terminal_only": condition(8, 0, 0.0),
        "missing": condition(1, 1, None),
        "too_many_wrong": condition(5, 5, bound + 0.101),
        "on_limit": condition(1, 2, bound + 0.10, continuous=0.5),
        "same_rank": condition(2, 1, 0.0, continuous=0.5),
        "less_continuous": condition(1, 2, 0.0, continuous=0.4),
    }
    order = tuple(options)[2:]
    chosen, eligibility = selection(options, order)
    assert chosen == "on_limit"
    assert eligibility == {
        "terminal_only": "no_gain_in_both_correct_counts",
        "missing": "no_scored_decisions_for_constraint",
        "too_many_wrong": "false_confirmation_over_limit",
        "on_limit": "eligible",
        "same_rank": "eligible",
        "less_continuous": "eligible",
    }
    assert selection(options, order[:3])[0] is None
