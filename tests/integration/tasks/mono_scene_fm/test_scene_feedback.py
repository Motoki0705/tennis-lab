"""Ablations on the same tiny V-JEPA clip, with real FK and masked player slots."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.tasks.mono_scene_fm.inference.euler import generate
from src.tasks.mono_scene_fm.models.feedback import LimbFK, ball_rays, sample_grid
from src.tasks.mono_scene_fm.models.process import Process
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.training.data import Dataset, statistics
from src.tasks.mono_scene_fm.training.objective import fk_loss, flow_loss
from src.tasks.mono_scene_fm.training.runner import LAST, RECOVERY, train
from src.utils.artifact_store import LocalArtifactStore
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import (
    CPU,
    _vjepa_example,
    feedback_body,
)


@pytest.fixture(autouse=True)
def body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)


def test_relative_fk_huber_translation_mask_shape_and_gradients() -> None:
    fk = LimbFK(Path("ckpt"))
    _, src = _vjepa_example("e024-vjepa-fk")
    truth = src.target()
    assert fk.relative(truth).shape == (src.frames, 4, 22, 3)
    valid = torch.zeros_like(src.weights().players)
    valid[0, 0] = 1
    static = truth.static.clone()
    static[0, 0] += 0.8  # Only joint 1 moves by 0.25 * 0.8 m.
    static[1:] = torch.nan
    players = truth.players.clone()
    players[..., :3] += 20
    players[~valid.bool()] = torch.nan
    estimate = Scene(truth.ball, players.requires_grad_(), static.requires_grad_())
    loss = fk_loss(fk, estimate, truth, valid)
    assert loss.item() == pytest.approx(0.1 * (0.20 - 0.05) / 66)
    loss.backward()
    assert torch.isfinite(players.grad).all() and torch.isfinite(static.grad).all()
    assert static.grad[0, 0].item() == pytest.approx(0.025 / 66)
    assert static.grad[0, 10] != 0 and not static.grad[1:].any()
    assert not players.grad[..., :3].any() and not players.grad[1:].any()
    assert fk_loss(fk, estimate, truth, valid * 0) == 0
    rotated = truth.players.clone()
    rotated[0, 0, 4] = 0.5
    turned = truth._replace(players=rotated.requires_grad_())
    fk_loss(fk, turned, truth, valid).backward()
    assert rotated.grad[0, 0, 4].abs() > 0


VARIANTS = ("e022-vjepa-contact", "e023-vjepa-reread", "e024-vjepa-fk")


@pytest.mark.parametrize("name", VARIANTS)
def test_zero_start_and_first_estimate(name, monkeypatch):
    cfg, src = _vjepa_example(name)
    stats = statistics([src])
    base, _ = _vjepa_example("e013-vjepa-fm")
    torch.manual_seed(42)
    reference = Velocity(base).eval()
    initial = torch.get_rng_state()
    torch.manual_seed(42)
    model = Velocity(cfg).eval()
    assert torch.equal(torch.get_rng_state(), initial)
    for key, value in reference.state_dict().items():
        assert torch.equal(model.state_dict()[key], value)
    calls = []
    model.register_forward_hook(lambda _, args, out: calls.append((args, out)))
    monkeypatch.setattr(Process, "time", lambda *_: torch.tensor(0.7))

    def loss(net):
        return flow_loss(net, src, stats, torch.Generator(), feedback=True)

    baseline, terms = loss(reference), loss(model)
    (state, s, first), first_prediction = calls[0]
    (_, _, second), prediction = calls[1]
    assert len(calls) == 2 and first.local is None and first.contact is None
    process = Process(cfg)
    mid = stats.decode(process.estimate(state, first_prediction, s))
    if cfg.contact:
        assert second.contact[..., 5].any() and not second.contact.requires_grad
        assert second.contact.isfinite().all() and second.contact.abs().max() <= 4
    if cfg.reread:
        xyz = torch.cat([mid.ball[:, None], mid.players[..., :3]], dim=1)
        expected = sample_grid(src.features, 2, src.pose.camera, xyz, None)
        torch.testing.assert_close(second.local, expected)
        assert not second.local.requires_grad
    extra = 0
    if cfg.fk_weight:
        final = stats.decode(process.estimate(state, prediction, s))
        expected = fk_loss(model.fk, final, src.target(), src.weights().players)
        torch.testing.assert_close(terms["fk"], expected)
        extra = cfg.fk_weight * expected
    torch.testing.assert_close(terms["total"], baseline["total"] + extra)
    terms["total"].backward()
    for head in (model.local_projection, model.contact_projection):
        if head is not None:
            assert not head.weight.any() and head.weight.grad.abs().sum() > 0

    def sample(net):
        return generate(
            net, stats, src.features, src.frames, pose=src.pose, ball_2d=src.ball_2d
        )

    calls.clear()
    torch.testing.assert_close(sample(reference), sample(model), rtol=0, atol=0)
    assert len(calls) == cfg.steps * (2 if cfg.reread else 1)
    if cfg.reread:
        for ((x, s, before), prediction), ((y, t, after), _) in zip(
            calls[::2], calls[1::2], strict=True
        ):
            assert x is y and s is t and before.local is None
            mid = stats.decode(process.estimate(x, prediction, s))
            torch.testing.assert_close(after.local, model.reread(before, mid).local)


def test_ray_is_present_before_any_3d_estimate():
    cfg, src = _vjepa_example("e027-vjepa-ray")
    baseline = cfg.model_copy(update={"ball_ray": False})
    torch.manual_seed(42)
    old = Velocity(baseline).eval()
    torch.manual_seed(42)
    model = Velocity(cfg).eval()
    assert set(model.state_dict()) - set(old.state_dict()) == {"ray_projection.weight"}
    for key, value in old.state_dict().items():
        assert torch.equal(model.state_dict()[key], value)
    points = src.ball_2d.clone()
    points[0, 3] = 0
    first = model.condition(src.features, src.frames, src.pose, points)
    assert not first.ball_2d[0].any()
    rays = ball_rays(src.pose.camera, points)
    expected = model.detection(first.ball_2d / model.pose_scale) + model.ray_projection(
        rays
    )
    torch.testing.assert_close(first.ball_embedding, expected)
    assert not torch.equal(
        first.ball_embedding, model.detection(first.ball_2d / model.pose_scale)
    )
    flow_loss(model, src, statistics([src]), torch.Generator(), feedback=True)[
        "total"
    ].backward()
    assert model.ray_projection.weight.grad.abs().sum() > 0


def test_missing_detection_and_empty_slot_cannot_change_visible_outputs():
    cfg, src = _vjepa_example("e022-vjepa-contact")
    model = Velocity(cfg.model_copy(update={"reread": True})).eval()
    with torch.no_grad():
        model.contact_projection.weight.fill_(0.001)
        model.local_projection.weight.normal_()
    points = src.ball_2d.clone()
    points[1] = 0
    estimated = Scene(*(v.clone().requires_grad_() for v in src.target()))
    slots = (True, False, True, False)

    def visible():
        cond = model.condition(
            src.features, src.frames, src.pose, points, player_slots=slots
        )
        feedback = model.feedback(cond, estimated)
        assert not feedback.contact.requires_grad and not feedback.local.requires_grad
        assert not feedback.contact[1].any() and not feedback.contact[:, 1::2].any()
        assert not feedback.local[:, 2::2].any()
        out = model(estimated, torch.tensor(0.5), feedback)
        return out.ball, out.players[:, ::2], out.static[::2]

    before = visible()
    with torch.no_grad():
        points[1, :3] = 1e4
        estimated.players[:, 1::2] += 100
        estimated.static[1::2] += 100
    torch.testing.assert_close(visible(), before, atol=0, rtol=0)


@pytest.mark.parametrize("name", VARIANTS)
def test_resume_augmented_feedback(name, tmp_path):
    cfg, src = _vjepa_example(name)
    cfg = cfg.model_copy(update=dict(updates=2, checkpoint_every=1))
    val = replace(src, row=dict(src.row, clip="clip_002", split="val"))
    data = Dataset([src], [val], dict(smoke=False), cfg.features, pinned=True)
    a = LocalArtifactStore(tmp_path / "full")
    b = LocalArtifactStore(tmp_path / "resume")
    train(cfg, data, a, "rev", CPU)
    train(cfg, data, b, "rev", CPU, a.local_root / RECOVERY[1])
    full, resumed = (
        torch.load(store.local_root / LAST, weights_only=True) for store in (a, b)
    )
    for key in ("model", "ema", "optimizer", "scheduler", "rng"):
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)


def test_web_and_ball_only_updates_do_not_require_smpl_targets():
    from src.tasks.mono_scene_fm.training.synthetic import BallExample, ball_loss
    from src.tasks.mono_scene_fm.training.web_2d import WebExample, web_loss

    cfg, src = _vjepa_example("e022-vjepa-contact")
    cfg = cfg.model_copy(update=dict(reread=True, fk_weight=40.0))
    stats = statistics([src])
    # Web updates keep their single s=0 projection loss. No 3D supervision.
    model = Velocity(cfg)
    web = WebExample(
        "web", "train", src.features, src.pose, src.ball_2d, (True, False, True, False)
    )
    terms = web_loss(model, web, stats, torch.Generator())
    assert "fk" not in terms and torch.isfinite(terms["total"])
    # Synthetic examples have neither video nor occupied player slots.
    model = Velocity(cfg.model_copy(update=dict(video_dropout=0.3)))
    ball = BallExample(
        "ball",
        src.target().ball,
        src.weights().ball.bool(),
        src.pose.camera,
        src.ball_2d,
    )
    terms = ball_loss(model, ball, stats, torch.Generator(), feedback=True)
    assert "fk" not in terms and torch.isfinite(terms["total"])
    terms["total"].backward()
    assert model.contact_projection is not None and model.local_projection is not None
    assert not model.contact_projection.weight.grad.any()
    assert model.local_projection.weight.grad is None
