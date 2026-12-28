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
from src.tasks.mono_scene_fm.training.runner import train
from src.tasks.mono_scene_fm.training.saving import LAST, RECOVERY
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


def test_wider_ray_limit_keeps_the_match_generation(monkeypatch):
    """The match cameras are within both limits, so E027 generates the same scene."""
    from src.tasks.mono_scene_fm.models import feedback

    cfg, src = _vjepa_example("e027-vjepa-ray")
    model, stats = Velocity(cfg).eval(), statistics([src])

    def sample(height):
        camera = src.pose.camera.clone()
        camera[2, 6] = height  # the fixture looks along the vertical axis
        pose = src.pose._replace(camera=camera)
        return generate(
            model, stats, src.features, src.frames, pose=pose, ball_2d=src.ball_2d
        )

    match, broadcast = sample(3.0), sample(10.0)
    monkeypatch.setattr(feedback, "RAY_CENTRE_LIMIT", 4.0)
    torch.testing.assert_close(sample(3.0), match, rtol=0, atol=0)
    assert not torch.equal(sample(10.0).ball, broadcast.ball)


def test_combined_run_reduces_to_each_single_change(monkeypatch):
    """E029: rays, limb FK, Web masks and the floor act in the same model."""
    from src.tasks.mono_scene_fm.training import web_2d

    cfg, src = _vjepa_example("e029-vjepa-comb-web")
    stats = statistics([src])
    web = web_2d.WebExample(
        "web", "train", src.features, src.pose, src.ball_2d, (True, False, True, False)
    )
    torch.manual_seed(42)
    model = Velocity(cfg).eval()
    assert model.ray_projection is not None and model.fk is not None

    def single(name):
        """Another experiment on exactly these weights, without unused rays."""
        config, _ = _vjepa_example(name)
        net = Velocity(config).eval()
        extra = net.load_state_dict(model.state_dict(), strict=False)
        assert not extra.missing_keys
        assert set(extra.unexpected_keys) <= {"ray_projection.weight"}
        return net

    def match(net):
        return flow_loss(net, src, stats, torch.Generator(), feedback=True)

    def mixed(net):
        return web_2d.web_loss(net, web, stats, torch.Generator())

    # Match updates: the losses of E027 plus the FK term, and never the floor.
    terms, ray = match(model), match(single("e027-vjepa-ray"))
    assert terms.keys() - ray.keys() == {"fk"} and terms["fk"] > 0
    for key in ray.keys() - {"total"}:
        assert torch.equal(terms[key], ray[key])
    assert torch.equal(terms["total"], ray["total"] + 40.0 * terms["fk"])
    model.zero_grad()
    terms["total"].backward()
    assert model.ray_projection.weight.grad.abs().sum() > 0
    # The same model without Web clips, as in e029-vjepa-comb.
    assert all(
        torch.equal(value, terms[key])
        for key, value in match(single("e029-vjepa-comb")).items()
    )

    # Web updates: projection plus the floor, never FK against a missing teacher.
    monkeypatch.setattr(web_2d, "ANKLE_FLOOR_M", 5.0)  # every ankle is below
    below = mixed(model)
    names = {"below_ankles", "below_ball"}
    assert "fk" not in below and names <= below.keys() and below["below_ankles"] > 0
    half = 0.5 * (below["below_ankles"] + below["below_ball"])
    projection = 0.5 * (below["detected_limbs"] + below["detected_ball"])
    torch.testing.assert_close(below["total"], projection + 0.38 * half)
    model.zero_grad()
    below["total"].backward()
    assert model.ray_projection.weight.grad.abs().sum() > 0
    # The rays change the Web prediction. Without them E024 and E026 remain.
    before = mixed(single("e026-vjepa-web"))
    assert not torch.equal(before["detected_ball"], below["detected_ball"])
    with torch.no_grad():
        model.ray_projection.weight.zero_()
    old, plain = match(single("e024-vjepa-fk")), match(model)
    assert old.keys() == plain.keys()
    assert all(torch.equal(old[key], plain[key]) for key in old)
    after = mixed(model)
    assert after.keys() - before.keys() == names
    for key in before.keys() - {"total"}:
        assert torch.equal(before[key], after[key])


def test_closest_point_replaces_only_the_ray_input():
    """E030 has the weights of E029. Only the values of the six channels differ."""
    cfg, src = _vjepa_example("e030-vjepa-point")
    base, _ = _vjepa_example("e029-vjepa-comb")
    stats = statistics([src])
    torch.manual_seed(42)
    model = Velocity(cfg).eval()
    centre = Velocity(base).eval()
    centre.load_state_dict(model.state_dict(), strict=True)
    points = src.ball_2d.clone()
    points[0] = 0
    first = model.condition(src.features, src.frames, src.pose, points)
    rays = ball_rays(src.pose.camera, points, "closest")
    detected = model.detection(first.ball_2d / model.pose_scale)
    torch.testing.assert_close(
        first.ball_embedding, detected + model.ray_projection(rays)
    )
    # Without a detection the ball token knows nothing about the camera.
    assert torch.equal(first.ball_embedding[0], detected[0])
    other = centre.condition(src.features, src.frames, src.pose, points)
    assert not torch.equal(other.ball_embedding[0], detected[0])

    def loss(net):
        return flow_loss(net, src, stats, torch.Generator(), feedback=True)

    assert not torch.equal(loss(model)["total"], loss(centre)["total"])
    with torch.no_grad():
        for net in (model, centre):
            net.ray_projection.weight.zero_()
    for a, b in zip(loss(model).values(), loss(centre).values(), strict=True):
        assert torch.equal(a, b)


def _hidden_example():
    """Everything at times 1 and 2, player 0 at time 3, the ball at time 4."""
    from src.tasks.mono_scene_fm.training.occlusion import Hidden

    cfg, src = _vjepa_example("e030-vjepa-general")
    hidden = Hidden(torch.zeros(5, 4, dtype=torch.bool), torch.zeros(5).bool())
    hidden.players[1:3] = True
    hidden.ball[1:3] = True
    hidden.players[3, 0] = True
    hidden.ball[4] = True
    # Other coordinates and scores, only where they are hidden.
    joints, points = src.pose.joints.clone(), src.ball_2d.clone()
    joints[hidden.players] = torch.tensor([10.0, 20.0, 0.3, 1.0])
    points[hidden.ball] = torch.tensor([10.0, 20.0, 0.6, 1.0])
    moved = replace(src, pose=src.pose._replace(joints=joints), ball_2d=points)
    return cfg, src, hidden, moved


@pytest.mark.parametrize("feedback", [False, True])
def test_hidden_detections_equal_missing_ones_but_keep_the_3d_loss(feedback):
    from src.tasks.mono_scene_fm.training.occlusion import hide

    cfg, src, hidden, moved = _hidden_example()
    model, stats = Velocity(cfg).eval(), statistics([src])

    def loss(example, hidden=None):
        return flow_loss(
            model, example, stats, torch.Generator(), feedback=feedback, hidden=hidden
        )

    terms = loss(src, hidden)
    # No trace of the coordinates in the input or in the projected difference.
    assert all(torch.equal(v, terms[k]) for k, v in loss(moved, hidden).items())
    assert not torch.equal(loss(moved)["total"], loss(src)["total"])
    # The same path as a detector that found nothing.
    pose, points = hide(src.pose, src.ball_2d, hidden)
    missing = replace(src, pose=pose, ball_2d=points)
    assert all(torch.equal(v, terms[k]) for k, v in loss(missing).items())
    assert not torch.equal(terms["total"], loss(src)["total"])
    # The teacher at a hidden time still counts.
    teacher = dict(src.teacher, ball_3d=src.teacher["ball_3d"].copy())
    teacher["ball_3d"][4] += 1
    assert not torch.equal(
        loss(replace(src, teacher=teacher), hidden)["ball"], terms["ball"]
    )


def test_hidden_web_detections_stay_in_the_projection_loss():
    from src.tasks.mono_scene_fm.training.web_2d import WebExample, web_loss

    cfg, src, hidden, moved = _hidden_example()
    model, stats = Velocity(cfg).eval(), statistics([src])

    def loss(joints, points, hidden=hidden):
        pose = src.pose._replace(joints=joints)
        web = WebExample("web", "train", src.features, pose, points, (True,) * 4)
        return web_loss(model, web, stats, torch.Generator(), hidden=hidden)

    terms = loss(src.pose.joints, src.ball_2d)
    shown = loss(src.pose.joints, src.ball_2d, None)
    for name in ("limbs", "ball"):
        count = f"{name}_points"
        assert terms[count] == shown[count] > 0  # the same detections are scored
    assert not torch.equal(terms["total"], shown["total"])
    # A moved hidden ball changes its own error only. The prediction is the same.
    ball = loss(src.pose.joints, moved.ball_2d)
    assert not torch.equal(ball["detected_ball"], terms["detected_ball"])
    assert torch.equal(ball["detected_limbs"], terms["detected_limbs"])
    limbs = loss(moved.pose.joints, src.ball_2d)
    assert not torch.equal(limbs["detected_limbs"], terms["detected_limbs"])
    assert torch.equal(limbs["detected_ball"], terms["detected_ball"])


def test_only_training_updates_hide_detections():
    from src.tasks.mono_scene_fm.training import runner

    cfg, src = _vjepa_example("e030-vjepa-general")
    often = cfg.model_copy(update=dict(detection_dropout=0.9, dropout=0.0))
    never = often.model_copy(update=dict(detection_dropout=0.0))
    stats = statistics([src])

    def models(config):
        torch.manual_seed(42)
        return Velocity(config)

    # Validation and generation use the same weights with every detection.
    a, b = (runner.monitor(models(c), stats, [src], CPU) for c in (often, never))
    assert a == b

    def rows(config):
        updater = runner.Updater(models(config), stats, torch.Generator())
        return [updater.step(src) for _ in range(6)]

    first, again, plain = rows(often), rows(often), rows(never)
    assert [r["train"] for r in first] == [r["train"] for r in again]
    hidden = [r["hidden_times"] for r in first]
    assert hidden == [r["hidden_times"] for r in again]
    assert not any("hidden_times" in r for r in plain)
    # Before the first difference the noise and the feedback coins are the same.
    for r, h, p in zip(first, hidden, plain, strict=True):
        if h["ball"] or any(h["players"]):
            assert r["train"] != p["train"]
            break
        assert r["train"] == p["train"]
    else:
        pytest.fail("Nothing was hidden")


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
