import json
from itertools import islice

import pytest

from src.tasks.mono_scene_fm.selfcorrect.order import steps
from src.tasks.mono_scene_fm.waiting.order import (
    ORDER,
    Update,
    View,
    compare,
    digest,
    read,
    updates,
    write,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import tiny

VIEWS = [View(f"clip-cam{i}", 10 + i, 100 * i + 7, 3 * i) for i in range(4)]


def log_of(cfg, total):
    """What the run writes, from the steps that it takes."""
    return [
        dict(
            step=step.done + 1,
            name=VIEWS[step.view].name,
            flipped=step.mirrored,
            frames=VIEWS[step.view].frames,
            feature_bytes=VIEWS[step.view].feature_bytes,
            draws=[dict(s=d.s, kind=d.kind) for d in step.draws],
            redrawn=step.redrawn,
            seconds=1.0,
        )
        for step in islice(steps(cfg, len(VIEWS)), total)
    ]


def text(rows):
    return [json.dumps(row) for row in rows]


def test_the_order_is_that_of_a_log_and_says_how_far_the_log_goes():
    cfg = tiny()
    order, drawn = updates(cfg, 4, 30)
    assert compare(VIEWS, order, drawn, text(log_of(cfg, 30))) == 30
    assert compare(VIEWS, order, drawn, text(log_of(cfg, 11))) == 11
    assert {(u.view, u.mirrored) for u in order[:8]} == {
        (view, mirrored) for view in range(4) for mirrored in (False, True)
    }
    with pytest.raises(ValueError, match="more than 30"):
        compare(VIEWS, order, drawn, text(log_of(cfg, 31)))


@pytest.mark.parametrize(
    "key", ["step", "name", "flipped", "frames", "feature_bytes", "draws", "redrawn"]
)
def test_one_difference_in_one_update_ends_the_check(key):
    cfg = tiny()
    rows = log_of(cfg, 30)
    other = {
        "name": "clip-cam9",
        "flipped": not rows[16]["flipped"],
        "redrawn": not rows[16]["redrawn"],
        "draws": [*rows[16]["draws"][:-1], dict(s=0.5, kind="projected")],
    }
    rows[16][key] = other.get(key, 1)
    with pytest.raises(ValueError, match=rf"Update 17, view \d: .*\['{key}'\]"):
        compare(VIEWS, *updates(cfg, 4, 30), text(rows))


def test_the_same_order_gives_the_same_files(tmp_path):
    order = [Update(3, True, 2), Update(0, False, 0)]
    for name in ("a", "b"):
        write(VIEWS, order, tmp_path / name)
        assert read(tmp_path / name) == (VIEWS, order)
    assert digest(tmp_path / "a") == digest(tmp_path / "b")
    write(VIEWS, order[::-1], tmp_path / "b")
    assert digest(tmp_path / "a")[ORDER] != digest(tmp_path / "b")[ORDER]
