"""From measured gradients to the weights of the losses of the contacts."""

import pytest

from src.tasks.mono_scene_fm.selfcorrect.weights import (
    EARLY,
    NEEDS,
    STEP,
    as_table,
    at_limit,
    floor_weight,
    settle,
    weights,
)


def test_the_weights_follow_the_registered_rule():
    """0.05 for each loss of the contacts and 0.04 for each of the flight, on average over
    all rows, and at most 0.3 in nearly all rows where a loss is active."""

    def row(s: float, **norms: float) -> dict:
        terms = {name: dict(loss=1.0, norm=norm) for name, norm in norms.items()}
        return dict(quarter=0, s=s, e035=dict(loss=1.0, norm=2.0), terms=terms)

    usual = dict(heatmap=0.2, tte=0.4, hitter=1.0, velocity=1.0, dynamics=4.0)
    rows = [row(0.5, **usual, reach=0.0, floor=0.0) for _ in range(90)]
    rows += [row(0.5, **usual, reach=0.8, bounce=2.0) for _ in range(8)]
    rows += [row(0.5, **usual, floor=5.0) for _ in range(2)]
    found = weights(rows)
    assert found.keys() == NEEDS.keys()
    # The norm is half as large beside that of E035, and what counts ``s`` a quarter.
    assert found["heatmap"]["weight"] == 0.5 and found["hitter"]["weight"] == 0.1
    assert found["tte"]["weight"] == 0.25 and found["tte"]["within_event"] == 0.5
    assert found["velocity"]["weight"] == 0.16 and found["dynamics"]["weight"] == 0.04
    # Active in 8 of 100: 0.05 / (0.08 * 0.2) is 3.1, and 0.2 times that is too much.
    assert found["reach"]["active"] == 8 and found["reach"]["capped"]
    assert found["reach"]["weight"] == 1.5
    assert found["bounce"]["weight"] == 0.6
    # Too rare for a median: at most 1, and at most 0.3 in the hardest of these rows.
    assert found["floor"] == dict(
        rows=100, active=2, at_limit=False, high=1.25, capped=True, weight=0.24
    )
    assert found["contact"] == dict(rows=100, active=0, at_limit=False, weight=1.0)
    assert not at_limit(found)
    # What was asked for, and what an upper bound left of it.
    assert found["hitter"]["reached"] == pytest.approx(0.05)
    assert found["bounce"]["target"] == pytest.approx(0.04)
    assert found["bounce"]["reached"] == pytest.approx(0.6 * 0.08 * 0.5)
    for r in rows[-2:]:
        r["terms"]["floor"]["norm"] = 0.4
    assert weights(rows)["floor"]["weight"] == 1.0
    # One outlier does not decide, and a tail does.
    rows[0]["terms"]["velocity"]["norm"] = 1000.0
    assert weights(rows)["velocity"]["weight"] == 0.16
    for r in rows[:6]:
        r["terms"]["velocity"]["norm"] = 1000.0
    assert weights(rows)["velocity"]["weight"] == 0.0012


def test_what_pulls_at_nothing_gets_no_weight_without_limit():
    """As heads that have learned to be right, beside the fresh ones of a run."""

    def row(**norms: float) -> dict:
        terms = {name: dict(loss=1.0, norm=norm) for name, norm in norms.items()}
        return dict(quarter=0, s=1.0, e035=dict(loss=1.0, norm=1.0), terms=terms)

    small = dict(heatmap=0.02, tte=1e-3, hitter=1e-7, reach=1e-4, velocity=0.005)
    found = weights([row(**small)] * 20)
    limited = {name for name, r in found.items() if r["at_limit"]}
    assert limited == {"heatmap", "tte", "hitter", "reach"}
    assert [found[n]["weight"] for n in small] == [2, 2, 2, 10, 8]
    assert found["tte"]["within_event"] == 1
    assert found["hitter"]["reached"] == pytest.approx(2e-7)
    lines = at_limit(found)
    assert len(lines) == 4 and lines[2].startswith("hitter: 2 is the largest weight")
    assert "2e-07 over all rows, and not its 0.05" in lines[2]


@pytest.mark.parametrize(
    "start,largest,by,weight",
    [
        (0.05, 0.02, "limit", 10),  # 2 / 0.05 is 40, and 0.3 / 0.02 is 15
        (0.8, 0.02, "start", 2.5),
        (0.8, 0.9, "early", 0.33),
        (0.8, 0.0, "start", 2.5),  # it never pulled there: no bound
    ],
)
def test_the_smallest_of_three_bounds_is_the_weight_of_the_floor(
    start, largest, by, weight
):
    found = floor_weight(start, largest)
    assert (found["decided_by"], found["weight"]) == (by, weight)
    assert ("early" in found["bounds"]) == (largest > 0)


def reports() -> tuple[dict, dict, dict]:
    """``measured``, ``start`` and ``early``, where all ratios are ten times as large."""

    def rows(size: float) -> list[dict]:
        terms = {name: dict(loss=1.0, norm=size) for name in NEEDS}
        quiet = terms | dict(floor=dict(loss=0.0, norm=0.0))
        return [
            dict(name=f"v{i}", s=0.5, e035=dict(loss=1.0, norm=1.0), terms=x)
            for i, x in enumerate([terms, terms, quiet])
        ]

    alike = dict(config=dict(name="e036-e"), events_sha256="e")
    chosen = {name: dict(weight=0.1) for name in NEEDS} | dict(floor=dict(weight=10.0))
    return (
        dict(alike, step=STEP, reference=False, rows=rows(0.1), weights=chosen),
        dict(alike, losses={name: dict(mean=0.5) for name in NEEDS}),
        dict(alike, step=EARLY, reference=True, rows=rows(1.0)),
    )


def test_the_early_checkpoint_changes_the_weight_of_the_floor_alone():
    measured, start, early = reports()
    found = settle(measured, start, early)
    assert {n: r["weight"] for n, r in found.items()} == dict.fromkeys(NEEDS, 0.1) | {
        "floor": 0.6  # 0.3 over the largest ratio of 0.5, below 2 / 0.5
    }
    # With their weights: the loss at the start, and the ratios of the early checkpoint.
    assert found["floor"]["at_start"] == pytest.approx(0.3)
    assert found["floor"]["early_largest"] == pytest.approx(0.3)
    assert found["floor"]["early_active"] == 2
    assert found["heatmap"]["early_median"] == pytest.approx(0.1)
    assert found["velocity"]["early_median"] == pytest.approx(0.05)  # counts ``s``
    assert found["velocity"]["at_start"] == pytest.approx(0.05)  # has it already
    assert as_table(found).count("\n") == len(NEEDS) + 1


@pytest.mark.parametrize(
    "report,change,error",
    [
        (0, dict(step=EARLY), "measurement of update 25000"),
        (2, dict(step=STEP), "reference of update 5000"),
        (2, dict(reference=False), "reference of update 5000"),
        (1, dict(events_sha256="other"), "start: another events_sha256"),
        (2, dict(config={}), "early: another config"),
        (2, dict(rows=[]), "other views or times"),
    ],
)
def test_reports_that_do_not_belong_together_give_no_weights(report, change, error):
    found = list(reports())
    found[report] |= change
    with pytest.raises(ValueError, match=error):
        settle(*found)
