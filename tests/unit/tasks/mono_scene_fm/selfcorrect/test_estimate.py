"""The time of the run from its first updates, against a machine whose costs are known."""

from functools import partial
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.job import estimate
from src.tasks.mono_scene_fm.selfcorrect.order import steps
from src.tasks.mono_scene_fm.selfcorrect.schedule import draws_a_picture
from src.tasks.mono_scene_fm.selfcorrect.study import Study
from tests.support.tasks.mono_scene_fm.selfcorrect import tiny

VIEWS, TIMED, BETWEEN = 40, 20, 0.004
FRAME_BYTES = 200_000  # of a packed frame of the video
CFG = tiny(updates=3000)


def seconds_of(frames, draws):
    """A drawing costs far more than the rest, for the whole view and once."""
    kinds = [d.kind for d in draws]
    fed = sum(k != "alone" for k in kinds)
    return (
        0.03
        + 1e-4 * frames
        + 1e-4 * frames * fed
        + 6e-3 * frames * bool(draws_a_picture(draws))
    )


@pytest.fixture
def machine():
    """40 views of 60 to 1,180 times. Every other grid stays on the shared disk."""
    lengths = np.random.default_rng(5).integers(60, 1180, VIEWS).tolist()
    views = [
        SimpleNamespace(
            frames=n, disk=SimpleNamespace(nbytes=n * 10**6) if i % 2 else None
        )
        for i, n in enumerate(lengths)
    ]
    data = SimpleNamespace(train=[*views, *views])

    def bytes_of(step):
        view = views[step.view]
        grid = view.disk.nbytes if view.disk else 0
        return grid + view.frames * FRAME_BYTES * step.redrawn

    def run(mb_per_s):
        """The rows of the first updates, and the seconds that they took together."""
        rows, read, busy = [], 0, 0.0
        for step in islice(steps(CFG, VIEWS), TIMED):
            read += bytes_of(step)
            busy += bytes_of(step) / (1e6 * mb_per_s)
            frames = views[step.view].frames
            rows.append(
                dict(
                    frames=frames,
                    draws=[dict(s=d.s, kind=d.kind) for d in step.draws],
                    redrawn=step.redrawn,
                    seconds=seconds_of(frames, step.draws),
                    read_bytes=read,
                    read_busy_seconds=busy,
                )
            )
        return rows, sum(r["seconds"] for r in rows) + TIMED * BETWEEN

    films = [n * FRAME_BYTES for n in lengths]
    every = list(islice(steps(CFG, VIEWS), CFG.total))
    return SimpleNamespace(
        estimate=partial(
            estimate, Study(NAME), CFG, partial(steps, CFG, VIEWS), data, films
        ),
        run=run,
        seconds=np.mean([seconds_of(views[s.view].frames, s.draws) for s in every]),
        bytes=np.mean([bytes_of(s) for s in every]),
        share=np.mean([s.redrawn for s in every]),
    )


def test_the_kinds_and_lengths_of_the_whole_run_count(machine):
    rows, seconds = machine.run(mb_per_s=1e6)
    found = machine.estimate(rows, seconds)
    assert found["update_seconds"] == pytest.approx(machine.seconds + BETWEEN, rel=1e-6)
    # The first updates alone would be wrong by more than the margin of the check.
    share = found["redrawn_share"]
    assert share["run"] == pytest.approx(machine.share)
    assert abs(share["timed"] - share["run"]) > 0.03
    assert abs(seconds / TIMED / found["update_seconds"] - 1) > 0.1


def test_a_slow_disk_decides(machine):
    rows, seconds = machine.run(mb_per_s=80)
    found = machine.estimate(rows, seconds)
    assert found["disk_bytes_per_update"] == pytest.approx(machine.bytes)
    assert found["read_mb_per_s"] == pytest.approx(80)
    expected = machine.bytes / 80e6
    assert expected > found["update_seconds_by_work"]
    assert found["update_seconds"] == pytest.approx(expected)


def test_reads_that_were_not_measured_are_no_estimate(machine):
    rows, seconds = machine.run(mb_per_s=80)
    still = [r | dict(read_bytes=0, read_busy_seconds=0.0) for r in rows]
    with pytest.raises(ValueError, match="No read"):
        machine.estimate(still, seconds)
