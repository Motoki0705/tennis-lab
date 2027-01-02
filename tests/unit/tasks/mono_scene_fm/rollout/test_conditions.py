"""Which steps the compared generations share."""

import pytest

from src.tasks.mono_scene_fm.rollout.conditions import (
    EARLIER,
    NONE,
    Condition,
    every,
    other_seeds,
    to_choose,
    to_report,
    tree,
)
from src.tasks.mono_scene_fm.rollout.sampler import Displacements

RULE: Displacements = "step-before"


@pytest.mark.parametrize("rule", ["step-before", "last-start"])
def test_every_condition_goes_through_what_it_reads(rule):
    conditions = to_choose(16, rule)
    nodes, paths = tree(conditions, 16)
    assert len(conditions) == len(paths) == 18 + 17 + 2
    for c in conditions:
        path = [nodes[i] for i in paths[c.name]]
        assert [n.number for n in path] == list(range(1, 17))
        assert tuple(n.read for n in path[1:]) == c.reads(16)
        assert [n.parent for n in path] == [None, *paths[c.name][:-1]]
    # Nothing is made twice, and nothing that no condition needs.
    assert len({(n.parent, n.read) for n in nodes}) == len(nodes)
    assert {i for path in paths.values() for i in path} == set(range(len(nodes)))


def test_only_the_steps_on_the_way_have_to_stay():
    nodes, _ = tree(to_choose(16, RULE), 16)
    way: list[int] = []
    for i, node in enumerate(nodes):
        del way[node.number - 1 :]
        assert (way[-1] if way else None) == node.parent
        way.append(i)


def test_a_drawing_is_the_only_difference_to_its_control():
    for c in to_choose(16, RULE):
        if c.drawn and c.visual and c.rule == RULE:
            pairs = zip(c.reads(16), c._replace(visual=False).reads(16), strict=True)
            apart = [t for t, (a, b) in enumerate(pairs, 1) if a != b]
            assert apart == list(c.drawn)
            assert all(a.since for a in c.reads(16))


def test_what_is_shared():
    nodes, paths = tree(to_choose(16, RULE), 16)
    drawn = sum(n.read is not None and n.read.redrawn for n in nodes)
    # {4,8,12} begins as {4}, and all steps in a row as {1}.
    assert drawn == 15 + 2 + 14 + 3
    # The first displacement is 0 anyway.
    none, one = (Condition(s, False, RULE).name for s in (NONE, (1,)))
    assert paths[none] == paths[one]
    assert len(nodes) < sum(map(len, paths.values())) * 0.55


def test_the_stages_after_the_choice():
    found = other_seeds(RULE, (15,), EARLIER)
    nodes, _ = tree(found, 16)
    assert [(c.seed, c.drawn) for c in found] == [
        (seed, s) for seed in (1, 2) for s in (NONE, (15,), EARLIER)
    ]
    assert sum(n.parent is None for n in nodes) == 2
    report = to_report(RULE, every(16))
    assert [(c.drawn, c.visual) for c in report] == [
        (every(16), True),
        (NONE, True),
        (every(16), False),
    ]
    for wrong in (lambda: other_seeds(RULE, (3,), (3,)), lambda: to_report(RULE, NONE)):
        with pytest.raises(ValueError, match="set"):
            wrong()
    with pytest.raises(ValueError, match="twice"):
        tree([*report, report[1]], 16)
