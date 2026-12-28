from itertools import islice

import pytest

from src.tasks.mono_scene_fm.selfcorrect.order import films, steps
from src.tasks.mono_scene_fm.selfcorrect.schedule import of_update
from src.tasks.mono_scene_fm.training.runner import order_at
from tests.support.tasks.mono_scene_fm.selfcorrect import tiny


def test_an_epoch_has_every_view_as_it_is_and_mirrored():
    cfg = tiny()
    found = list(islice(steps(cfg, 5), 30))
    for epoch in range(3):
        part = found[10 * epoch : 10 * (epoch + 1)]
        assert {(s.view, s.mirrored) for s in part} == {
            (view, mirrored) for view in range(5) for mirrored in (False, True)
        }
    assert [s.done for s in found] == list(range(30))
    assert [s.view + 5 * s.mirrored for s in found] == [
        order_at(i, 10, cfg.seed) for i in range(30)
    ]
    assert [s.draws for s in found] == [of_update(cfg, i) for i in range(30)]


@pytest.mark.parametrize("start", [0, 7, 10, 23])
def test_a_restart_goes_on_with_the_same_updates(start):
    cfg = tiny()
    whole = list(islice(steps(cfg, 5), 40))
    assert list(islice(steps(cfg, 5, start), 40 - start)) == whole[start:]


def test_films_are_exactly_those_that_a_drawing_needs():
    cfg = tiny()
    found = list(films(cfg, 5, 3, 400))
    expected = [s for s in islice(steps(cfg, 5), 400) if s.redrawn and s.done >= 3]
    assert found == expected
    # 1 - 0.85^4 of the updates.
    assert len(found) / 397 == pytest.approx(0.478, abs=0.07)
    assert any(s.mirrored for s in found) and not all(s.mirrored for s in found)
