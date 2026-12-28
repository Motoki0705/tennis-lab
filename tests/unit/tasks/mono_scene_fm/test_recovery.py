"""Which views the recovery check takes, and what it calls a failure."""

import threading
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training import usage
from src.tasks.mono_scene_fm.training.data import Example
from src.tasks.mono_scene_fm.training.recovery import (
    VIDEO_RULES,
    Run,
    choose_views,
    compare,
    flow_subject,
)

FLOW = flow_subject(experiments()["e033-b"])


def view(
    clip: int,
    camera: int,
    frames: int = 20,
    *,
    step: float = 1.0,
    ball: int | None = None,
    joints: int | None = None,
) -> Example:
    """A ball that moves ``step`` px per time, and the first detections of each kind."""
    points = torch.zeros(frames, 4)
    points[:, 0] = step * torch.arange(frames)
    points[:, 2:] = 1
    points[frames if ball is None else ball :] = 0
    pose = torch.ones(frames, 4, 17, 4)
    pose[frames if joints is None else joints :] = 0
    return Example(
        dict(clip=f"clip_{clip:03}", camera=f"cam{camera}", split="train"),
        dict(frame=np.arange(frames)),
        {},
        torch.empty(0),
        Skeleton(pose, torch.zeros(3, 7)),
        points,
    )


def test_views_follow_lengths_and_detections_in_the_order_of_the_rules() -> None:
    plain = [view(c, v) for c in range(20, 24) for v in range(4)]
    special = [
        view(9, 1, 50, step=90),  # longest before fastest, and all views tie on length
        view(9, 0, 50),
        view(3, 2, 7, ball=0),
        view(4, 3, step=30),
        view(5, 0, step=20),
        view(5, 1, step=25),  # the same clip only once
        view(6, 0, ball=3, joints=2),
        view(7, 0, ball=5),
        view(8, 0, joints=4),
        view(8, 1, joints=4),
        view(10, 2, joints=9),
    ]
    chosen = choose_views(plain + special)
    assert [v.example.name for v in chosen] == [
        "clip_009-cam0",
        "clip_003-cam2",
        "clip_004-cam3",
        "clip_005-cam1",
        "clip_006-cam0",
        "clip_007-cam0",
        "clip_008-cam0",
        "clip_010-cam2",
    ]
    assert [v.value for v in chosen] == pytest.approx(
        [50, 7, 30, 25, 17 / 20, 15 / 20, 16 / 20, 11 / 20]
    )
    assert [v.example.name for v in choose_views((plain + special)[::-1])] == [
        v.example.name for v in chosen
    ]


def test_ball_speed_uses_neighbouring_detections_only() -> None:
    clips = [view(c, 0) for c in range(8)]
    jump = clips[5]
    assert jump.ball_2d is not None
    # 500 px, but over a time without a detection.
    points = jump.ball_2d.clone()
    points[10], points[11:, 0] = 0, points[11:, 0] + 500
    steady = view(6, 0, step=1.5)
    chosen = choose_views([*clips[:5], replace(jump, ball_2d=points), steady, clips[7]])
    assert chosen[2].example.name == "clip_006-cam0"
    assert chosen[2].value == 1.5


def test_too_few_clips_or_no_detections_are_refused() -> None:
    clips = [view(c, 0) for c in range(8)]
    with pytest.raises(ValueError, match="8 train clips"):
        choose_views(clips[:7])
    with pytest.raises(ValueError, match="detections"):
        choose_views([*clips[:7], replace(clips[7], ball_2d=None)])


def unseen(
    clip: int,
    frames: int = 20,
    *,
    singles: bool = False,
    ball: int | None = None,
    poses: int | None = None,
) -> Example:
    """A view of a run without 2D inputs, and its labels before they end."""
    slots = (True, not singles, True, not singles)
    weight = np.tile(np.float32(slots), (frames, 1))
    weight[frames if poses is None else poses :] = 0
    labelled = np.arange(frames) < (frames if ball is None else ball)
    return Example(
        dict(clip=f"clip_{clip:03}", camera="cam0", split="train"),
        dict(frame=np.arange(frames)),
        dict(ball_weight=labelled.astype(np.float32), player_weight=weight),
        torch.empty(0),
        player_slots=slots,
    )


def test_without_detections_the_views_follow_lengths_players_and_labels() -> None:
    views = [
        unseen(1, 90, singles=True),
        unseen(2, 5, singles=True),
        unseen(3, 60),
        unseen(4, 50),
        unseen(5, 70, singles=True),
        unseen(6, ball=3),
        unseen(7, singles=True, ball=5),
        unseen(8, singles=True, poses=15),  # an empty slot is no missing pose
        unseen(9, poses=19),
    ]
    chosen = choose_views(views, VIDEO_RULES)
    assert [v.example.name for v in chosen] == [
        f"clip_{i:03}-cam0" for i in (1, 2, 3, 4, 5, 6, 7, 8)
    ]
    assert [v.value for v in chosen] == pytest.approx(
        [90, 5, 60, 50, 70, 17 / 20, 15 / 20, 5 / 20]
    )
    singles = [unseen(i, singles=True) for i in range(9)]
    with pytest.raises(ValueError, match="No train clip for: longest with two"):
        choose_views(singles, VIDEO_RULES)
    with pytest.raises(ValueError, match="chosen by their detections"):
        choose_views(views)


def finished(updates: int = 3) -> Run:
    rows = [
        dict(
            step=i,
            name=f"clip_{i}",
            frames=5,
            learning_rate=0.1 * i,
            feedback=i % 2 == 0,
            hidden_times=dict(players=[i, 0, 0, 0], ball=2),
            train=dict(total=2.0 / i, flow_time=0.25 * i),
            seconds=0.01 * i,
        )
        for i in range(1, updates + 1)
    ]
    moments = dict(
        step=torch.tensor(float(updates)),
        exp_avg=torch.tensor([0.5, 0.25]),
        exp_avg_sq=torch.tensor([0.5, 0.125]),
    )
    return Run(
        rows,
        dict(
            step=updates,
            model=dict(w=torch.tensor([1.0, 2.0])),
            ema=dict(w=torch.tensor([1.0, 1.5])),
            optimizer=dict(state={0: moments}, param_groups=[dict(lr=0.1, params=[0])]),
            scheduler=dict(last_epoch=updates, _last_lr=[0.1]),
            rng=torch.tensor([1, 2], dtype=torch.uint8),
            dropout_rng=torch.tensor([3, 4], dtype=torch.uint8),
        ),
    )


def test_equal_runs_pass_whatever_their_speed() -> None:
    other = finished()
    for row in other.rows:
        row["seconds"] = 9.0
    report = compare(FLOW, finished(), other, finished())
    assert not report["failed"] and report["failures"] == []
    for values in report["differences"].values():
        assert values["a_b"] == values["a_c"] == dict(max=0, rms=0)
        assert values["ratio"] == dict(max=None, rms=None)


def test_the_difference_of_equal_runs_is_the_scale_for_the_restarted_one() -> None:
    b, c = finished(), finished()
    b.state["model"]["w"] += torch.tensor([0.5, 0.0])
    c.state["model"]["w"] += torch.tensor([-1.0, 1.0])
    report = compare(FLOW, finished(), b, c)
    # The caller judges the size. It is no failure by itself.
    assert not report["failed"]
    weights = report["differences"]["model"]
    assert weights["a_b"] == pytest.approx(dict(max=0.5, rms=0.125**0.5))
    assert weights["a_c"] == dict(max=1, rms=1)
    assert weights["ratio"] == pytest.approx(dict(max=2, rms=8**0.5))


def in_state(*path: Any, value: Any) -> Callable[[Run], None]:
    def change(run: Run) -> None:
        target: Any = run.state
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


def in_row(key: str, value: Any) -> Callable[[Run], None]:
    return lambda run: run.rows[1].update({key: value})


@pytest.mark.parametrize("repeatable", [True, False])
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (in_row("name", "clip_3"), r"update 2 differs in \['name'\]"),
        (in_row("feedback", False), "feedback"),
        (in_row("hidden_times", dict(players=[0] * 4, ball=2)), "hidden_times"),
        (in_row("train", dict(total=1.0, flow_time=0.0)), "flow_time"),
        (lambda run: run.rows.pop(), "2 updates, 3 in A"),
        (in_state("step", value=2), "update number"),
        (in_state("scheduler", "last_epoch", value=2), "scheduler"),
        (in_state("rng", value=torch.zeros(2, dtype=torch.uint8)), "noise generator"),
        (in_state("dropout_rng", value=None), "dropout generator"),
        (
            in_state("optimizer", "state", 0, "step", value=torch.tensor(1.0)),
            "optimizer update numbers",
        ),
    ],
)
def test_what_the_seed_fixes_must_agree_even_when_the_gpu_does_not_repeat(
    change: Callable[[Run], None], message: str, repeatable: bool
) -> None:
    a, b, c = finished(), finished(), finished()
    if not repeatable:
        for values in (
            b.state["model"]["w"],
            *b.state["optimizer"]["state"][0].values(),
        ):
            if values.ndim:
                values += 0.1
        b.rows[0]["train"]["total"] += 0.1
    assert not compare(FLOW, a, b, deepcopy(c))["failed"]
    change(c)
    report = compare(FLOW, a, b, c)
    assert report["failed"]
    with pytest.raises(AssertionError, match=message):
        raise AssertionError("; ".join(report["failures"]))


@pytest.mark.parametrize("key", ["model", "ema"])
def test_repeatable_weights_must_be_equal_after_the_restart(key: str) -> None:
    c = finished()
    c.state[key]["w"][1] = c.state[key]["w"][1].nextafter(torch.tensor(9.0))
    assert compare(FLOW, finished(), finished(), c)["failures"] == [
        f"C: {key} differs, and A and B are equal"
    ]


def test_non_finite_weights_name_the_last_example() -> None:
    b = finished()
    b.state["ema"]["w"][0] = torch.nan
    with pytest.raises(FloatingPointError, match="B: non-finite ema.*clip_3"):
        compare(FLOW, finished(), b, finished())


def test_watch_keeps_the_lowest_values_and_reports_a_failed_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda:0")
    free = iter([70, 20, 50])
    failed = threading.Event()

    def measure(_: torch.device) -> tuple[int, int]:
        value = next(free, None)
        if value is None:
            failed.set()
            raise RuntimeError("no device")
        return value, 80

    monkeypatch.setattr(torch.cuda, "mem_get_info", measure)
    with (
        pytest.raises(RuntimeError, match="no device"),
        usage.watch(device, seconds=0.001) as seen,
    ):
        assert failed.wait(timeout=5)
    assert seen["samples"] == 3
    assert (seen["gpu_total_bytes"], seen["gpu_min_free_bytes"]) == (80, 20)
    assert 0 < seen["ram_min_available_bytes"] <= usage.ram_available() * 2


def test_shared_pages_are_told_apart_from_private_memory() -> None:
    from src.tasks.mono_scene_fm.training.pinned import SharedRegion, anonymous_file

    before = usage.process_memory()
    size = 64 * 2**20
    with anonymous_file() as file:
        file.truncate(size)
        mapped = SharedRegion(file, size // 2).tensor()
        mapped.fill_(1)
        after = usage.process_memory()
        del mapped
    shared = after["shared_rss_bytes"] - before["shared_rss_bytes"]
    private = after["peak_private_bytes"] - before["peak_private_bytes"]
    assert size <= shared < size + 2**22 and private < size / 2
