"""Contracts independent of any match, model assets or GPU."""

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.generate_dataset.inputs import court_rotation
from src.tasks.mono_scene_fm.generate_dataset.synthetic import (
    BOUNCE,
    LIMIT,
    NET,
    SHOT,
    STRIDE,
    Pattern,
    Rally,
    pattern,
    simulate,
)
from src.tasks.mono_scene_fm.generate_dataset.synthetic_views import (
    Detector,
    jitter,
    phases,
)
from src.tasks.mono_scene_fm.training.pilot import config, decision, errors
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.court import HALF_SINGLES_WIDTH, SERVICE_LINE_DISTANCE


def test_full_flight_contacts_and_closed_intervals() -> None:
    plans = [
        Pattern(False, ("ground", "volley", "double")),
        Pattern(True, ("ground", "fault")),
        Pattern(False, ("let",)),
        Pattern(False, ("ground", "in")),
    ]
    a, b, c, d = simulate(plans, np.random.default_rng(74))
    assert [k for _, k in a.events] == [SHOT, BOUNCE, SHOT, SHOT, BOUNCE, BOUNCE]
    assert [k for _, k in b.events] == [SHOT, BOUNCE, SHOT, NET]
    assert [k for _, k in c.events] == [SHOT, NET]
    assert [k for _, k in d.events] == [SHOT, BOUNCE, SHOT, NET, BOUNCE, BOUNCE]
    for rally in (a, b, c, d):
        xyz, events = rally.samples()
        assert np.isfinite(xyz).all() and np.all(xyz[:, 2] >= 0)
        assert len(xyz) == events[-1, 0] // STRIDE + 1
        assert (np.diff(events[:, 0]) > 0).all()
        assert np.array_equal(xyz, rally.path.numpy()[::8])
        s = events[0, 0]
        assert rally.path[s - 1, 2] > rally.path[s, 2]
        assert bool(rally.path[s, 2] < 0.5) == rally.plan.underhand
        for t, k in events:
            if k == BOUNCE:
                assert rally.path[t, 2] == 0
        if rally is not c:
            x, y, _ = rally.path[events[1, 0]]
            assert abs(x) <= HALF_SINGLES_WIDTH and abs(y) <= SERVICE_LINE_DISTANCE
            assert x * rally.path[s, 0] < 0 and y * rally.path[s, 1] < 0


def test_illegal_returns_and_budget_fail_loudly() -> None:
    with pytest.raises(ValueError, match="continuation"):
        pattern(
            ["shot", "bounce", "bounce", "shot"],
            ["serve_overhead", "bounce", "bounce", "volley"],
        )
    with pytest.raises(ValueError, match="Illegal"):
        simulate([Pattern(True, ("volley", "last"))], np.random.default_rng(42))
    r = Rally(Pattern(True, ("last",)), torch.zeros(1, 3))
    for _ in range(63):
        r.reject("out")
    with pytest.raises(RuntimeError, match="64"):
        r.reject("out")
    assert LIMIT == 64


def test_canonical_projection_and_conditioned_noise() -> None:
    rng = np.random.default_rng(7)
    k = np.array([[400.0, 0, 384], [0, 415, 224], [0, 0, 1]])
    raw = PinholeCamera("cam2", k, np.eye(3), np.array([0.0, -2.0, 20.0]))
    q = court_rotation(True)
    cam = raw.half_turned(True)
    xyz = rng.uniform(-1, 1, (2000, 3))
    uv, _ = raw.project(xyz)
    np.testing.assert_allclose(cam.project(xyz @ q.T)[0], uv)
    noisy = jitter(cam, rng)
    assert np.max(abs(noisy.center - cam.center)) <= 0.05
    assert abs(noisy.intrinsic[0, 0] / 400 - 1) <= 0.005
    assert not np.array_equal(noisy.rotation, cam.rotation)
    clean, _ = noisy.project(xyz)
    phase: np.ndarray = np.zeros(len(xyz), int)
    points = np.column_stack(
        (clean + [3.0, -4.0], np.full(len(xyz), 0.8), np.ones(len(xyz)))
    )
    points[np.arange(len(xyz)) % 10 < 4] = 0
    model = Detector()
    model.observe(noisy, xyz, phase, points)
    draws = model.draw(noisy, xyz, phase, rng)
    keep = draws[:, 3] > 0
    assert 0.54 < keep.mean() < 0.66
    np.testing.assert_allclose(
        np.linalg.norm(draws[keep, :2] - clean[keep], axis=1), 5, atol=4e-5
    )
    assert not draws[~keep].any()
    assert np.mean(~keep[1:][~keep[:-1]]) > 0.65
    with pytest.raises(ValueError, match="No train"):
        model.draw(noisy, xyz, phase + 1, rng)


def test_event_offsets_metrics_and_gates() -> None:
    phase = phases(17, np.array([6.5]), np.array([SHOT]))
    assert np.array_equal(np.flatnonzero(phase == SHOT), np.arange(5, 10))
    assert phase[4] == 5 and phase[10] == 9 and phase[14] == 0
    cfg = config()
    assert config(ball_ray=True).model_dump() == cfg.model_dump() | {"ball_ray": True}
    assert (cfg.width, cfg.heads, cfg.layers, cfg.updates, cfg.warmup_updates) == (
        256,
        4,
        4,
        6000,
        300,
    )
    target = torch.zeros(2, 3)
    pred = torch.tensor([[3.0, 4.0, 0.0], [100.0, 0.0, 0.0]])
    rot = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert errors(pred, target, torch.tensor([True, False]), rot) == (5.0, 4.0)
    assert decision(3, 2.5, 3.75)
    assert not decision(3.01, 2.5, 4) and not decision(3, 2.51, 4)
    assert not decision(3, 2.5, 3.74)
