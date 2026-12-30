"""The generations that try to keep the gain of a drawing, from one training on."""

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect import estimates, job, lasting_tables
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.score import (
    BEFORE,
    LASTING,
    REGISTERED,
    SHOWN,
    STEADY,
)
from src.utils.io import load_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    RUN,
    host,
    world,
)

__all__ = ["host", "world"]  # the fixtures
CARRIED, DRAWN, MOVING, SHORT = LASTING
VIEWS = dict(match_001=1, match_006=4)
CHANGED = ("ball_3d", "player_position")


def test_each_leaves_its_scenes_its_errors_and_all_its_estimates(host):
    host.patch.setattr(job, "check_first", lambda *_: dict(passed=True))
    host.start(RUN, "train", NAME)
    real = job.finished

    def finished(*arguments):
        """After so few updates a drawing changes nothing that would be seen here."""
        network, *others = real(*arguments)
        rng = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in network.parameters():
                p += 0.1 * torch.randn(p.shape, generator=rng)
        return network, *others

    host.patch.setattr(job, "finished", finished)
    main = host.start("20261231T000000Z-00ab", "evaluate", NAME, RUN, "main")
    output = host.start("20261231T000001Z-00ab", "evaluate", NAME, RUN, "lasting")
    (kept,) = (p for p in host.runs.rglob(job.ESTIMATES) if p.is_dir())
    summary = load_json(output / "summary.json")
    assert [*summary["result"]] == [s.name for s in LASTING] == summary["planned"]
    assert not list(output.rglob(job.ESTIMATES))  # nothing of it goes to Drive
    for sampler in LASTING:
        for part, count in VIEWS.items():
            place = output / sampler.name / part
            views = load_json(place / "views.json")
            assert len(views) == count == len([*(place / "predictions").iterdir()])
            for view in views:
                name = f"{view['clip']}-{view['camera']}.npz"
                its = estimates.load(kept / sampler.name / part / name)
                assert len(its.scenes) == sampler.steps + 1
                with np.load(place / "predictions" / name) as scored:
                    last = its.scenes[-1].arrays()
                    assert all(np.array_equal(last[k], scored[k]) for k in scored)
                    check(sampler, view, scored, main, kept / sampler.name / part, name)
    # The tables take the files as they are. On the CPU two jobs make the same.
    result = lasting_tables.summarize(output, main, partial=False)
    assert all(found["same"] for found in result["checks"].values())
    assert {p: x["views"] for p, x in result["sets"].items()} == VIEWS
    text = lasting_tables.markdown(result)
    assert all(label in text for label in result["labels"].values())


def check(sampler, view, scored, main, kept, name):
    assert view["calls"]["drawing"] == 3
    assert all(x > 0 for x in view[STEADY].values())
    assert [s["step"] for s in view["steps"]] == [*range(1, sampler.steps + 1)]
    reads = [s["step"] for s in view["steps"] if s["redrawn"]]
    assert reads == {
        CARRIED: [5, 9, 13],
        DRAWN: [*range(5, 17)],
        MOVING: [*range(5, 17)],
        SHORT: [2, 3, 4],
    }[sampler]
    assert (BEFORE in view) == (kept / BEFORE).exists() == (sampler == CARRIED)
    if sampler != CARRIED:
        return
    # Without what was added it is the registered generation, of another job.
    part = kept.name
    (usual,) = (
        v
        for v in load_json(main / REGISTERED.name / part / "views.json")
        if f"{v['clip']}-{v['camera']}.npz" == name
    )
    before = view[BEFORE]
    assert before["metrics"] == usual["metrics"] != view["metrics"]
    assert before["steps"] == usual["steps"] != view["steps"]
    assert STEADY not in usual and before[STEADY] != view[STEADY]
    assert before["metrics"].keys() == {*SHOWN}
    path = estimates.load(kept / BEFORE / name)
    assert len(path.scenes) == 17
    with np.load(main / REGISTERED.name / part / "predictions" / name) as x:
        end = path.scenes[-1].arrays()
        assert all(np.array_equal(end[k], x[k]) for k in x)
        for key in x:
            assert np.array_equal(x[key], scored[key]) == (key not in CHANGED)


def test_a_condition_without_drawings_has_nothing_to_keep(host, capsys):
    with pytest.raises(SystemExit):
        host.start(RUN, "evaluate", "e036-a", RUN, "lasting")
    assert "draws nothing" in capsys.readouterr().err
