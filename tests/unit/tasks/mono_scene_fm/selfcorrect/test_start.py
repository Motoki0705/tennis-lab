"""The losses before a network has learned, without a network."""

from itertools import islice

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect.gradients import Viewed, nothing_is_drawn
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.objective import losses
from src.tasks.mono_scene_fm.selfcorrect.order import steps
from src.tasks.mono_scene_fm.selfcorrect.schedule import Draw
from src.tasks.mono_scene_fm.selfcorrect.start import (
    Fresh,
    at_start,
    first_draws,
    summary,
)
from src.tasks.mono_scene_fm.selfcorrect.weights import LATE, NEEDS
from tests.support.tasks.mono_scene_fm.rally import EveryClip
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    Sticks,
    example,
    kept_all,
    statistics_of,
    tiny,
)

E = "e036-e"


def test_a_new_network_loses_exactly_this_in_both_predictions():
    """Of the video, the feedback and the size of the network nothing is left."""
    cfg, e = tiny(E), example(frames=9)
    known, stats, fk = EveryClip().of(e), statistics_of(e), Sticks()
    times = (0.0, 0.2, 0.9)
    kept = kept_all(cfg)
    torch.manual_seed(cfg.seed)
    real = losses(
        SceneNetwork(cfg),
        fk,
        e,
        stats,
        [Draw(s, "projected" if s else "alone", kept, kept) for s in times],
        torch.Generator().manual_seed(5),
        nothing_is_drawn,
        None,
        known,
    )
    assert list(real.second) == [1, 2]
    for i, second in real.second.items():
        assert {k: float(v) for k, v in second.items()} == {
            k: float(v) for k, v in real.first[i].items()
        }
    found = at_start(
        Fresh(cfg),
        fk,
        stats,
        Viewed(e, known),
        [Draw(s, "alone", (), ()) for s in times],
        torch.Generator().manual_seed(5),
    )
    # No contact of this view is seen from both sides, and that is no loss of zero.
    assert found["terms"].keys() == NEEDS.keys() - {"bounce", "contact"}
    assert found["terms"]["floor"] > 0
    for name, value in found["terms"].items():
        parts = [
            float(x[name]) * (s if name in LATE else 1)
            for x, s in zip(real.first, times, strict=True)
        ]
        assert value == pytest.approx(sum(parts) / 3, rel=1e-6), name
    added = sum(float(x[f"weighted_{n}"]) for x in real.first for n in NEEDS)
    total = sum(float(x["total"]) for x in real.first)
    assert found["e035"] == pytest.approx((total - added) / 3, rel=1e-5)


def test_every_view_has_the_draws_of_its_first_update():
    cfg = tiny(E)
    found = first_draws(cfg, 5)
    assert sorted(found) == list(range(5))
    for step in islice(steps(cfg, 5), 10):
        if not step.mirrored:
            assert [d.s for d in found[step.view]] == [d.s for d in step.draws]
            assert {d.kind for d in found[step.view]} == {"alone"}


def test_a_view_without_targets_does_not_lower_the_mean():
    rows = [dict(terms=dict.fromkeys(NEEDS, 1.0)) for _ in range(2)]
    rows += [dict(terms=dict.fromkeys(NEEDS, 4.0) | dict(floor=7.0))]
    rows += [dict(terms={n: 1.0 for n in NEEDS if n != "floor"})]
    found = summary(rows)
    assert found["floor"] == dict(views=3, mean=3.0, largest=7.0)
    assert found["reach"]["views"] == 4
