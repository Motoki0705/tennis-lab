"""E033: paired conditions, hidden detections and recovery with the small network."""

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.inference.euler import generate
from src.tasks.mono_scene_fm.models.state import Scene, Statistics
from src.tasks.mono_scene_fm.models.transformer import Condition, Velocity
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training.data import Dataset, Example, statistics
from src.tasks.mono_scene_fm.training.objective import flow_loss
from src.tasks.mono_scene_fm.training.occlusion import Hidden, hide
from src.tasks.mono_scene_fm.training.runner import Updater, monitor, restore, train
from src.tasks.mono_scene_fm.training.saving import LAST, RECOVERY
from src.utils.artifact_store import LocalArtifactStore
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import (
    CPU,
    _vjepa_example,
    example,
    feedback_body,
)

RUNS = ("b", "m", "s", "ms")
UPDATES = 14


@pytest.fixture(autouse=True)
def body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)


def config(name: str) -> FlowConfig:
    cfg: FlowConfig = _vjepa_example(name)[0].model_copy(
        update=dict(
            updates=UPDATES,
            warmup_updates=2,
            schedule="cosine",
            checkpoint_every=5,
            validate_every=7,
        )
    )
    return cfg


def clip(name: str, frames: int, seed: int, split: str = "train") -> Example:
    """Random observations with gaps, and a teacher that moves."""
    rng = torch.Generator().manual_seed(seed)
    src = example(name, frames, split)

    def observed(shape: tuple[int, ...]) -> torch.Tensor:
        uv = torch.rand((*shape, 2), generator=rng) * 400
        score = 0.5 + torch.rand((*shape, 1), generator=rng) / 2
        points = torch.cat((uv, score, torch.ones_like(score)), -1)
        return points * (torch.rand((*shape, 1), generator=rng) < 0.8)

    camera = np.column_stack([src.table[k] for k in ("K", "R", "t")])
    spec = config("e033-b").features[0]
    moved = torch.randn((frames, 4, 3), generator=rng).numpy()
    teacher = dict(src.teacher, player_position=src.teacher["player_position"] + moved)
    return replace(
        src,
        teacher=teacher,
        features=torch.randn(spec.shape(frames), generator=rng).bfloat16(),
        pose=Skeleton(observed((frames, 4, 17)), torch.from_numpy(camera).float()),
        ball_2d=observed((frames,)),
    )


def dataset(cfg: FlowConfig) -> Dataset:
    clips = [clip(f"clip_{i:03d}", n, i) for i, n in enumerate((31, 7, 44, 18))]
    # Shared statistics that differ from those of the train rows.
    stats = statistics([clips[0], clip("clip_009", 25, 9)])
    val = [clip("clip_100", 12, 100, "val")]
    return Dataset(clips, val, dict(smoke=False), cfg.features, stats=stats)


def rows(store: LocalArtifactStore) -> list[dict[str, Any]]:
    log = store.local_root / "logs/version_0/metrics.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()]


def hidden_counts(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if "hidden" in k or k == "valid_detections"}


def test_conditions_share_every_draw_except_their_own(tmp_path, monkeypatch) -> None:
    states: list[tuple[torch.Tensor, ...]] = []
    step = Updater.step

    def record(self: Updater, sample: Any, **options: Any) -> Any:
        row = step(self, sample, **options)
        states.append((self.rng.get_state(), torch.get_rng_state()))
        return row

    monkeypatch.setattr(Updater, "step", record)
    logs, draws, val = {}, {}, []
    for name in RUNS:
        cfg = config(f"e033-{name}")
        store = LocalArtifactStore(tmp_path / name)
        train(cfg, dataset(cfg), store, "x", CPU)
        logs[name], draws[name] = rows(store), states.copy()
        states.clear()
        val.append([row["val"]["flow_time"] for row in logs[name] if "val" in row])
    assert len(val[0]) == 2 and all(times == val[0] for times in val)
    for name in RUNS[1:]:
        for a, b in zip(logs["b"], logs[name], strict=True):
            for key in ("step", "name", "feedback", "learning_rate"):
                assert a[key] == b[key]
        # The same noise, u and dropout masks before and after every update.
        torch.testing.assert_close(draws[name], draws["b"], rtol=0, atol=0)

    def times(name: str) -> list[float]:
        return [row["train"]["flow_time"] for row in logs[name]]

    assert times("m") == times("b") and times("ms") == times("s")
    kept = 0
    for i, (old, new) in enumerate(zip(times("b"), times("s"), strict=True)):
        stream = random.Random(f"fm-time:42:{i}")
        keep = stream.random() >= 0.5 or old == 0
        z = torch.tensor(stream.gauss(0, 1), dtype=torch.float64)
        kept += keep
        assert new == (old if keep else z.sigmoid().float().item())
    assert 0 < kept < UPDATES and 0 in times("s")
    hidden = [hidden_counts(row) for row in logs["m"]]
    assert hidden == [hidden_counts(row) for row in logs["ms"]]
    assert not any(hidden_counts(row) for row in logs["b"] + logs["s"])
    assert 0 < sum(row["hidden_detections"]["ball"] > 0 for row in hidden) < UPDATES


def test_hidden_values_leave_no_trace_in_condition_loss_or_gradient() -> None:
    src = clip("clip_000", 30, 3)
    assert src.pose is not None and src.ball_2d is not None
    mask = Hidden(torch.zeros(30, 4, dtype=torch.bool), torch.zeros(30).bool())
    mask.players[4:14, 1] = True
    mask.players[20:26] = True
    mask.ball[17:26] = True
    # Other coordinates and scores, also negative ones, and the opposite validity.
    joints, points = src.pose.joints.clone(), src.ball_2d.clone()
    for values, where in ((joints, mask.players), (points, mask.ball)):
        flag = 1 - values[where][..., 3:]
        values[where] = torch.cat((-7 * values[where][..., :3] - 3, flag), -1)
    other = replace(src, pose=Skeleton(joints, src.pose.camera), ball_2d=points)
    model = Velocity(config("e033-ms"))
    stats = statistics([src])
    calls: list[Any] = []
    model.register_forward_hook(lambda _, args, out: calls.append((args, out)))

    def run(sample: Example, hidden: Hidden | None) -> tuple[Any, ...]:
        calls.clear()
        model.zero_grad()
        torch.manual_seed(1)
        losses = flow_loss(
            model,
            sample,
            stats,
            torch.Generator().manual_seed(2),
            feedback=True,
            hidden=hidden,
            time_rng=random.Random(3),
        )
        losses["total"].backward()
        assert len(calls) == 2
        grads = {k: p.grad.clone() for k, p in model.named_parameters()}
        return losses, grads, *calls

    same = run(src, mask), run(other, mask)
    torch.testing.assert_close(*same, rtol=0, atol=0)
    visible = run(src, None)[0]["total"], run(other, None)[0]["total"]
    assert len({x.item() for x in (*visible, same[0][0]["total"])}) == 3


def test_hiding_keeps_camera_video_slots_teacher_and_its_projection(
    monkeypatch,
) -> None:
    src = clip("clip_000", 12, 3)
    assert src.pose is not None and src.ball_2d is not None
    slots = (True, True, False, True)
    absent = src.teacher["player_weight"] * np.array(slots, np.float32)
    src = replace(
        src,
        player_slots=slots,
        teacher=dict(src.teacher, player_weight=absent, player_pelvis_weight=absent),
    )
    everything = Hidden(torch.ones(12, 4, dtype=torch.bool), torch.ones(12).bool())
    model = Velocity(config("e033-m")).eval()
    pose, points = hide(src.pose, src.ball_2d, everything)

    def condition(pose: Skeleton, points: torch.Tensor) -> Condition:
        cond: Condition = model.condition(
            src.features, 12, pose, points, player_slots=slots
        )
        return cond

    seen, unseen = condition(src.pose, src.ball_2d), condition(pose, points)
    for key in ("visual", "offset", "phase", "key_mask"):
        assert torch.equal(getattr(seen, key), getattr(unseen, key))
    assert unseen.pose is not None and src.pose is not None
    assert torch.equal(unseen.pose.camera, src.pose.camera)
    # Only the camera centre is left of the ball input: 20 m below the court, which
    # the limit cuts at 8 units. No direction, no flag.
    centre = torch.tensor([[0.0, 0.0, -8.0, 0.0, 0.0, 0.0]])
    expected = model.detection.bias + model.ray_projection(centre)
    torch.testing.assert_close(unseen.ball_embedding, expected.expand(12, -1))
    assert not unseen.error.any() and not unseen.ball_error.any()
    assert seen.error.any() and seen.ball_error.any()
    # The same prediction has the same loss: no target or weight depends on hiding.
    fixed = Scene(torch.rand(12, 3), torch.rand(12, 4, 135), torch.rand(4, 11))
    monkeypatch.setattr(model, "forward", lambda *_: fixed)
    stats = statistics([clip("clip_001", 9, 4)])
    losses = [
        flow_loss(model, src, stats, torch.Generator().manual_seed(5), hidden=hidden)
        for hidden in (None, everything)
    ]
    assert losses[0]["projection_ball"] > 0 and losses[0]["fk"] > 0
    torch.testing.assert_close(*losses, rtol=0, atol=0)


def test_validation_and_generation_do_not_depend_on_the_recipe() -> None:
    val, train_clip = clip("clip_100", 40, 5, "val"), clip("clip_000", 20, 6)
    stats = statistics([train_clip])
    weights = Velocity(config("e033-b")).state_dict()
    results = []
    for name in RUNS:
        model = Velocity(config(f"e033-{name}"))
        model.load_state_dict(weights, strict=True)
        losses = monitor(model, stats, [val, train_clip], CPU)
        scene = generate(
            model, stats, val.features, 40, pose=val.pose, ball_2d=val.ball_2d
        )
        results.append((losses, scene))
    for result in results[1:]:
        torch.testing.assert_close(result, results[0], rtol=0, atol=0)


def test_the_teacher_is_absent_from_the_condition() -> None:
    src = clip("clip_000", 9, 3)
    teacher = {
        key: value[::-1].copy() * 3 + 1
        if value.dtype == np.float32 and "weight" not in key
        else value
        for key, value in src.teacher.items()
    }
    for key in ("ball_weight", "player_weight", "player_pelvis_weight"):
        teacher[key] = 1 - teacher[key]
    model = Velocity(config("e033-ms")).eval()
    stats = statistics([src])
    calls: list[Any] = []
    model.register_forward_hook(lambda _, args, out: calls.append(args))
    for sample in (src, replace(src, teacher=teacher)):
        flow_loss(model, sample, stats, torch.Generator(), time_rng=random.Random(1))
    (state, s, cond), (other_state, other_s, other) = calls
    assert not torch.equal(state.ball, other_state.ball) and torch.equal(s, other_s)
    torch.testing.assert_close(cond._asdict(), other._asdict(), rtol=0, atol=0)


def test_recovery_repeats_times_hidden_segments_and_every_state(tmp_path) -> None:
    cfg = config("e033-ms")
    data = dataset(cfg)
    full = LocalArtifactStore(tmp_path / "full")
    train(cfg, data, full, "x", CPU)
    interrupted = full.local_root / RECOVERY[1]  # after update 5
    resumed = LocalArtifactStore(tmp_path / "resumed")
    train(cfg, data, resumed, "x", CPU, interrupted)
    old, new = rows(full), rows(resumed)
    assert len(new) == UPDATES - 5
    timing = {"seconds", "prefetch_wait_seconds"}
    for a, b in zip(old[5:], new, strict=True):
        assert {k: v for k, v in a.items() if k not in timing} == {
            k: v for k, v in b.items() if k not in timing
        }
    # The part that ran twice hides detections and exchanges times.
    assert any(row["hidden_detections"]["ball"] for row in new)
    assert any(
        random.Random(f"fm-time:42:{row['step'] - 1}").random() < 0.5
        and row["train"]["flow_time"] > 0
        for row in new
    )
    a, b = (
        torch.load(store.local_root / LAST, weights_only=True)
        for store in (full, resumed)
    )
    for key in ("model", "ema", "optimizer", "scheduler", "rng", "dropout_rng"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    # The checkpoint has the statistics of the dataset, not those of the train rows.
    assert data.stats is not None
    for key in ("mean", "std"):
        torch.testing.assert_close(a[key], tuple(getattr(data.stats, key)))
    assert not torch.equal(a["mean"][0], statistics(data.train).mean.ball)
    up = torch.tensor(torch.inf)
    shifted = data.stats.std._replace(static=data.stats.std.static.nextafter(up))
    for stats, message in (
        (data.stats._replace(std=shifted), "different statistics"),
        (None, "share one set"),
    ):
        store = LocalArtifactStore(tmp_path / message)
        with pytest.raises(ValueError, match=message):
            train(cfg, replace(data, stats=stats), store, "x", CPU, interrupted)


def test_e029_keeps_its_layout_and_never_opens_as_e033(tmp_path) -> None:
    weights = Velocity(experiments()["e029-vjepa-comb"]).state_dict()
    layout = [(key, list(value.shape)) for key, value in weights.items()]
    # Computed with 8c6249d93.
    assert len(layout) == 164
    assert hashlib.sha256(json.dumps(layout).encode()).hexdigest() == (
        "35620a0770ba4111e5eb5760a320c34389528d903499970789d3e378faa2ac56"
    )
    cfg = config("e029-vjepa-comb")
    data = replace(dataset(cfg), stats=None)
    store = LocalArtifactStore(tmp_path / "run")
    train(cfg, data, store, "x", CPU)
    _, stats, _ = restore(store.local_root / LAST, cfg, data, "later", CPU)
    torch.testing.assert_close(stats, statistics(data.train), rtol=0, atol=0)
    for name in ("apair", *RUNS):
        with pytest.raises(ValueError, match="Incompatible checkpoint"):
            restore(store.local_root / LAST, config(f"e033-{name}"), data, "x", CPU)


def unit_statistics() -> Statistics:
    zeros = Scene(torch.zeros(3), torch.zeros(4, 135), torch.zeros(4, 11))
    return Statistics(zeros, Scene(*(torch.ones_like(x) for x in zeros)))


def test_a_position_without_a_pose_gives_gradients_only_to_the_pelvis(
    monkeypatch,
) -> None:
    src = clip("clip_000", 6, 3)
    pose: np.ndarray = np.ones((6, 4), np.float32)
    pose[2, 0] = 0
    pose[:, 1] = 0  # no pose at all, so its static values have no teacher either
    pelvis = pose.copy()
    pelvis[2, 0] = pelvis[4, 1] = 1
    teacher = dict(src.teacher, player_weight=pose, player_pelvis_weight=pelvis)
    model = Velocity(config("e033-ms"))
    output = Scene(torch.rand(6, 3), torch.rand(6, 4, 135), torch.rand(4, 11))
    for part in output:
        part.requires_grad_()
    monkeypatch.setattr(model, "forward", lambda *_: output)
    losses = flow_loss(
        model,
        replace(src, teacher=teacher),
        unit_statistics(),
        torch.Generator().manual_seed(0),
        time_rng=random.Random(0),
    )

    def gradients(key: str) -> tuple[torch.Tensor, torch.Tensor]:
        _, players, static = torch.autograd.grad(
            losses[key], output, retain_graph=True, materialize_grads=True
        )
        return players, static

    for key in ("pelvis", "projection_pelvis", "root", "body", "fk", "static", "total"):
        players, static = gradients(key)
        for time, slot in ((2, 0), (4, 1)):
            own = players[time, slot]
            assert own[:3].any() == (key in {"pelvis", "projection_pelvis", "total"})
            assert not own[3:].any()
        assert not players[[0, 1, 2, 3, 5], 1].any() and not static[1].any()
        assert players[0, 0].any() or key == "static"
    assert gradients("total")[1][0].any()


def nothing_valid(src: Example) -> Example:
    assert src.pose is not None and src.ball_2d is not None
    keys = ("ball_weight", "player_weight", "player_pelvis_weight")
    return replace(
        src,
        teacher=src.teacher | {k: np.zeros_like(src.teacher[k]) for k in keys},
        pose=Skeleton(torch.zeros_like(src.pose.joints), src.pose.camera),
        ball_2d=torch.zeros_like(src.ball_2d),
    )


def two_players(src: Example) -> Example:
    slots = (False, True, True, False)
    absent = {
        k: src.teacher[k] * np.array(slots, np.float32)
        for k in ("player_weight", "player_pelvis_weight")
    }
    return replace(src, teacher=src.teacher | absent, player_slots=slots)


def unchanged(src: Example) -> Example:
    return src


@pytest.mark.parametrize(
    ("frames", "change"), [(8, nothing_valid), (1, unchanged), (8, two_players)]
)
def test_losses_and_gradients_stay_finite(
    frames: int, change: Callable[[Example], Example]
) -> None:
    model = Velocity(config("e033-ms"))
    # A single time is the last of its clip, where the fixture has no ball teacher.
    src = change(clip("clip_000", frames, 3))
    everything = Hidden(
        torch.ones(frames, 4, dtype=torch.bool), torch.ones(frames).bool()
    )
    for hidden in (None, everything):
        losses = flow_loss(
            model,
            src,
            unit_statistics(),
            torch.Generator().manual_seed(0),
            feedback=True,
            hidden=hidden,
            time_rng=random.Random(0),
        )
        assert all(value.isfinite().all() for value in losses.values())
        assert bool(losses["total"] > 0) == bool(src.weights().players.any())
        model.zero_grad()
        losses["total"].backward()
        for parameter in model.parameters():
            assert parameter.grad is None or parameter.grad.isfinite().all()
