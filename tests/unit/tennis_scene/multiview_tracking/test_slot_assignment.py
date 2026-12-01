import pytest

from src.tennis_scene.multiview_tracking import slot_assignment
from src.tennis_scene.multiview_tracking.slot_assignment import (
    FragmentLink,
    assign_slots,
)


def test_exclusive_assignment_maximizes_both_slot_paths_together() -> None:
    # Fragments 2 and 3 occupy the same early interval, before both cores.
    # Fragment 2 is locally best for core 0, but is the only option for core 1.
    # Giving 3 to core 0 and 2 to core 1 yields .87 + .90, versus .95 otherwise.
    options = [
        FragmentLink(2, 0, 0.05, 0.1, None, 0.1, 3),
        FragmentLink(2, 1, 0.10, 0.2, None, 0.1, 3),
        FragmentLink(3, 0, 0.13, 0.3, None, 0.1, 3),
    ]
    result = assign_slots((0, 1), {i: 1.0 for i in range(4)}, options)
    assert result.diagnostics.status == "optimal"
    assignments = result.assignments
    assert [slot.fragments for slot in assignments] == [(3, 0), (2, 1)]
    assert [slot.links[0][1] for slot in assignments] == pytest.approx([0.82, 0.82])


def test_duplicate_observations_compete_across_distinct_slots() -> None:
    links = [
        FragmentLink(2, 0, 0.1, 0.2, None, 0.1, 3),
        FragmentLink(3, 1, 0.2, 0.3, None, 0.1, 3),
    ]
    rewards = dict.fromkeys(range(4), 1.0)
    result = assign_slots((0, 1), rewards, links, exclusive_groups=((2, 3),))
    assert [slot.fragments for slot in result.assignments] == [(2, 0), (1,)]

    conflict = assign_slots((0, 1), rewards, links, exclusive_groups=((0, 1),))
    assert conflict.assignments == ()
    assert conflict.diagnostics.status == "anchor_conflict"
    assert conflict.diagnostics.anchor_conflicts == ((0, 1),)
    assert conflict.diagnostics.calls == 0


@pytest.mark.parametrize(
    ("incumbent", "status"),
    [(True, "time_limit_feasible"), (False, "time_limit_no_solution")],
)
def test_timeout_distinguishes_valid_incumbent_from_no_solution(
    monkeypatch: pytest.MonkeyPatch,
    incumbent: bool,
    status: str,
) -> None:
    original = slot_assignment.milp

    def limited(*args: object, **kwargs: object) -> object:
        options = kwargs["options"]
        assert isinstance(options, dict) and 0 < options["time_limit"] <= 5.0
        result = original(*args, **kwargs)
        assert result.success
        result.status = 1
        result.success = False
        result.mip_gap = 0.19
        if not incumbent:
            result.x = None
        return result

    monkeypatch.setattr(slot_assignment, "milp", limited)
    result = assign_slots(
        (0,), {0: 1.0, 1: 1.0}, [FragmentLink(1, 0, 0.1, 0.2, None, 0.1, 3)]
    )
    assert result.diagnostics.status == status
    assert result.diagnostics.calls == 1
    assert result.diagnostics.margin_calls == 0
    if incumbent:
        assert result.diagnostics.mip_gap == pytest.approx(0.19)
        assert result.diagnostics.unresolved_margins == 1
        assert result.assignments[0].fragments == (1, 0)
        assert result.assignments[0].links[0][1] is None
    else:
        assert result.assignments == ()
        assert result.diagnostics.objective is None


def test_optimal_primary_keeps_margin_unknown_when_edge_exclusion_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = slot_assignment.milp
    calls = 0

    def limited(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        assert result.success
        if calls == 2:
            result.status = 1
            result.success = False
        return result

    monkeypatch.setattr(slot_assignment, "milp", limited)
    edge = FragmentLink(1, 0, 0.1, 0.2, None, 0.1, 3)
    result = assign_slots((0,), {0: 1.0, 1: 1.0}, [edge])
    assert result.diagnostics.status == "optimal"
    assert result.diagnostics.calls == 2
    assert result.diagnostics.margin_calls == result.diagnostics.unresolved_margins == 1
    assert result.assignments[0].links == ((edge, None),)
