import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec, FlowConfig
from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.evaluation.metrics import correspondence, pa_errors, score
from src.tasks.mono_scene_fm.evaluation.report import aggregate
from src.tasks.mono_scene_fm.inference.euler import generate
from src.tasks.mono_scene_fm.models.state import Scene, Statistics, noise
from src.tasks.mono_scene_fm.models.transformer import Velocity, temporal_phase
from src.tasks.mono_scene_fm.training.data import Example
from src.tasks.mono_scene_fm.training.objective import masked_mse
from src.tasks.mono_scene_fm.training.runner import lr_factor
from src.tasks.mono_scene_fm.training.timing import summarize, timing_config
from src.utils.paths import PROJECT_ROOT


def config(**changes: object) -> FlowConfig:
    values = dict(
        purpose="smoke",
        width=16,
        heads=2,
        layers=1,
        rope_max_rad_per_s=30.0,
        rope_base=10000.0,
        steps=4,
        tau="uniform",
        projection="linear",
        projection_rank=None,
        updates=4,
        learning_rate=0.001,
        warmup_updates=0,
        schedule="constant",
        ema_decay=None,
        checkpoint_every=2,
        validate_every=2,
    )
    return FlowConfig(**{**values, **changes})


def smoke_config() -> FlowConfig:
    path: Path = PROJECT_ROOT / "src/tasks/mono_scene_fm/configs/fm_smoke.json"
    cfg: FlowConfig = FlowConfig.model_validate_json(path.read_bytes())
    return cfg


def test_smoke_and_explicit_dimensions() -> None:
    cfg = smoke_config()
    assert cfg.purpose == "smoke"
    assert sum(p.numel() for p in Velocity(cfg).parameters()) == 1_174_731
    for key in (
        "rope_max_rad_per_s",
        "rope_base",
        "warmup_updates",
        "schedule",
        "ema_decay",
    ):
        with pytest.raises(ValueError, match=key):
            FlowConfig.model_validate(cfg.model_dump(exclude={key}))
    with pytest.raises(ValueError, match="RoPE"):
        config(heads=3)
    with pytest.raises(ValueError, match="rank"):
        config(projection="factorized")


def test_production_config_and_timing_are_independent_of_training_budget() -> None:
    path: Path = PROJECT_ROOT / "src/tasks/mono_scene_fm/configs/fm_d384_l6.json"
    raw = path.read_bytes()
    cfg = FlowConfig.model_validate_json(raw)
    assert cfg.purpose == "production" and cfg.generation_weights == "ema"
    assert (cfg.width, cfg.heads, cfg.layers, cfg.steps) == (384, 6, 6, 16)
    assert (cfg.tau, cfg.schedule, cfg.ema_decay) == ("logit_normal", "cosine", 0.999)
    assert (cfg.updates, cfg.warmup_updates) == (320_000, 1000)
    assert (cfg.checkpoint_every, cfg.validate_every) == (10_000, 4000)
    with torch.device("meta"):
        assert sum(p.numel() for p in Velocity(cfg).parameters()) == 21_050_315
    timed = timing_config(raw)
    assert [timed.learning_rate * lr_factor(timed, i) for i in range(40)] == [
        cfg.learning_rate * lr_factor(cfg, i) for i in range(40)
    ]
    for budget in (1, 1000):
        values = dict(json.loads(raw), updates=budget)
        assert timing_config(json.dumps(values).encode()) == timed
        with pytest.raises(ValueError, match="warmup|cosine"):
            FlowConfig.model_validate(values)
    with pytest.raises(ValueError, match="production"):
        timing_config(smoke_config().model_dump_json().encode())


def test_timing_fits_means_after_warmup_and_weights_by_train_frames() -> None:
    rows = []
    for i in range(20):
        # First two pairs are slow. The final short sample separates mean and median.
        for name, frames, seconds in (
            ("short", 10, 10.0 if i == 19 else 1.0),
            ("long", 30, 3.5),
        ):
            rows.append(
                dict(
                    name=name,
                    frames=frames,
                    seconds=100.0 if i < 2 else seconds,
                    peak_allocated=frames + i,
                    peak_reserved=frames + 100 - i,
                )
            )
    manifest = [dict(split="train", frames=f) for f in [10] * 120 + [30] * 56]
    manifest += [dict(split="val", frames=900)] * 44
    result = summarize(rows, manifest)
    short = result["examples"]["short"]
    assert short["measured_updates"] == 18
    assert (short["median_seconds"], short["mean_seconds"]) == (1.0, 1.5)
    assert (short["peak_allocated"], short["peak_reserved"]) == (29, 108)
    assert (result["peak_allocated"], result["peak_reserved"]) == (49, 130)
    assert result["linear_fit"] == pytest.approx(dict(a=0.5, b=0.1))
    assert result["predicted_epoch_seconds"] == pytest.approx(376)
    assert result["predicted_update_seconds"] == pytest.approx(376 / 176)
    assert result["updates_in_8h"] == 13_480
    with pytest.raises(ValueError, match="176"):
        summarize(rows, manifest[1:])


@pytest.mark.parametrize(
    "changes",
    [
        {"rope_max_rad_per_s": 0.0},
        {"rope_base": 1.0},
        {"warmup_updates": -1},
        {"warmup_updates": 5},
        {"schedule": "cosine", "warmup_updates": 4},
        {"schedule": "linear"},
        {"ema_decay": -0.1},
        {"ema_decay": 1.0},
    ],
)
def test_invalid_frequency_schedule_or_decay(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        config(**changes)


def test_warmup_and_zero_based_scheduler_endpoints() -> None:
    smoke = smoke_config()
    assert [lr_factor(smoke, n) for n in range(6)] == [0.25, 0.5, 0.75, 1, 1, 1]
    assert lr_factor(smoke, smoke.updates - 1) == 1
    cosine = config(schedule="cosine", warmup_updates=0)
    assert [lr_factor(cosine, n) for n in range(4)] == pytest.approx([1, 0.75, 0.25, 0])


def test_smoke_angular_step_through_longest_clip() -> None:
    phase = temporal_phase(torch.arange(1056), smoke_config())
    fastest = phase[:-4, 0].view(1056, 5)
    assert torch.equal(fastest.diff(dim=0), torch.ones(1055, 5))
    assert torch.count_nonzero(phase[-4:]) == 0


def test_initial_paired_queries() -> None:
    torch.manual_seed(42)
    model = Velocity(smoke_config())
    cond = model.condition(torch.zeros(1, 14, 24, 2048), 2)
    # Inspect actual Q after the learned projection. Each pair has identical state.
    projected = []
    for block in model.layers:
        with block.cross.query.register_forward_hook(
            lambda _layer, _inputs, q: projected.append(q.detach())
        ):
            block.attend_video(block.cross, torch.zeros(2, 5, model.cfg.width), cond)
    assert len(projected) == 2
    for q in projected:
        diff = q[0, :5] - q[0, 5:]
        assert diff.square().mean(-1).sqrt().min() >= 1 / 3


def test_patch_isolation_odd_last_center_and_temporal_positions() -> None:
    m = Velocity(config(rope_max_rad_per_s=15.0, rope_base=16.0))
    with torch.no_grad():
        m.offset.weight.fill_(1)
        m.offset.bias.zero_()
    features = torch.randn(2, 14, 24, 2048)
    cond = m.condition(features, 3)
    torch.testing.assert_close(cond.offset[:, 0, 0], torch.tensor([-1.0, 1.0, 0.0]))
    # With head width 8 and base 16 the frequency halves at each pair.
    step = torch.tensor([0.5, 0.25, 0.125, 0.0625])
    expected = torch.tensor([0] * 5 + [1] * 5 + [2] * 5 + [0] * 4)
    torch.testing.assert_close(cond.phase, expected[:, None] * step)
    assert m.grid[1, 0] == 0 and m.grid[24, 8] == 0
    assert m.grid[1, 8] == pytest.approx(np.sin(1)) and m.grid[24, 0] == pytest.approx(
        np.sin(1)
    )
    block = m.layers[0]
    q = torch.randn(3, 5, 16)
    x = block.attend_video(block.cross, q, cond)
    features[1].fill_(9.0)
    y = block.attend_video(block.cross, q, m.condition(features, 3))
    assert torch.equal(x[:2], y[:2]) and not torch.allclose(x[2], y[2])
    q[0].zero_()
    z = block.attend_video(block.cross, q, cond)
    assert torch.equal(x[1:], z[1:]) and not torch.allclose(x[0], z[0])
    with pytest.raises(ValueError, match="ceil"):
        m.condition(features, 2)


@pytest.mark.parametrize("stride", [1, 2])
@torch.no_grad()
def test_players_only_cross_attention_odd_tail_and_direct_video_path(stride) -> None:
    spec = FeatureSpec(
        version="tiny",
        backbone="tiny",
        revision=None,
        kind="video",
        grid=(2, 3),
        dim=8,
        frame_stride=stride,
    )
    torch.manual_seed(42)
    model = Velocity(config(features=(spec,), ball_visual=False)).eval()
    block = model.layers[0]
    block.modulate.weight.zero_()
    block.modulate.bias.zero_()
    model.offset.weight.fill_(1)
    model.offset.bias.zero_()
    state = noise(3, torch.Generator())
    grids = torch.randn(spec.shape(3))
    cond = model.condition(grids, 3)
    offsets = torch.tensor([-1.0, 1.0, 0.0] if stride == 2 else [0.0, 0.0, 0.0])
    assert torch.equal(cond.offset[:, 0, 0], offsets)
    before, queries = [], []
    # Remove the only path by which a player's visual update can reach the ball.
    with (
        block.register_forward_pre_hook(lambda _, args: before.append(args[0])),
        block.cross.query.register_forward_pre_hook(
            lambda _, args: queries.append(args[0])
        ),
        block.self_attn.register_forward_hook(
            lambda _, args, out: torch.zeros_like(out)
        ),
    ):
        original = model(state, torch.tensor(0.5), cond)
        grids[-1].add_(10)
        changed = model(state, torch.tensor(0.5), model.condition(grids, 3))
    assert queries[0].shape == (len(grids), 4 * stride, model.cfg.width)
    actual = queries[0].reshape(-1, 4, model.cfg.width)
    players = before[0][:-4].unflatten(0, (3, 5))[:, 1:]
    torch.testing.assert_close(actual[:3], block.norm(players) + offsets[:, None, None])
    assert not actual[3:].count_nonzero()
    assert torch.equal(original.ball, changed.ball)
    assert torch.equal(original.static, changed.static)
    assert torch.equal(original.players[:2], changed.players[:2])
    assert not torch.allclose(original.players[-1], changed.players[-1])


@pytest.mark.parametrize("ball_visual", [True, False])
def test_future_patch_reaches_first_time_and_static_through_self_attention(
    ball_visual,
) -> None:
    model = Velocity(
        config(projection="factorized", projection_rank=8, ball_visual=ball_visual)
    )
    features = torch.randn(2, 14, 24, 2048, requires_grad=True)
    scene = noise(4, torch.Generator())
    out = model(scene, torch.tensor(0.25), model.condition(features, 4))
    for value in (out.ball[0], out.static[2]):
        (grad,) = torch.autograd.grad(value.sum(), features, retain_graph=True)
        assert grad[1].abs().sum() > 0
    sum(x.square().mean() for x in out).backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
        for p in model.parameters()
    )


def test_mse_uses_valid_tokens_and_means_over_dimensions() -> None:
    target = Scene(
        torch.tensor([[3.0, 0.0, 0.0], [50.0, 50.0, 50.0]]),
        torch.full((2, 4, 135), 2.0),
        torch.full((4, 11), 3.0),
    )
    target.players[:, 0] = 99
    target.static[0] = 99
    pred = Scene(*(torch.zeros_like(x, requires_grad=True) for x in target))
    w = Scene(
        torch.tensor([1.0, 0.0]),
        torch.tensor([[0, 1, 1, 0], [0, 1, 1, 1]]),
        torch.tensor([0, 1, 1, 1]),
    )
    terms = masked_mse(pred, target, w, pelvis=w.players)
    assert {k: v.item() for k, v in terms.items()} == dict(
        ball=3, players=4, static=9, total=16
    )
    terms["total"].backward()
    for x, mask in zip(pred, w, strict=True):
        assert torch.equal(x.grad.abs().sum(-1) > 0, mask.bool())
    silent = w._replace(ball=torch.zeros(2))
    assert masked_mse(pred, target, silent, pelvis=w.players)["ball"] == 0
    # This loss has one mask for the whole player.
    with pytest.raises(ValueError, match="position without a pose"):
        masked_mse(pred, target, w, pelvis=torch.ones(2, 4))


def test_euler_left_endpoints_and_physical_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Velocity(config()).eval()
    calls = []

    def field(state, tau, cond):
        calls.append(tau.item())
        return Scene(*(torch.ones_like(x) * tau for x in state))

    monkeypatch.setattr(model, "forward", field)
    init = noise(1, torch.Generator().manual_seed(0))
    stats = Statistics(
        Scene(*(torch.full_like(x, 3.0) for x in init)),
        Scene(*(torch.full_like(x, 2.0) for x in init)),
    )
    out = generate(model, stats, torch.zeros(1, 14, 24, 2048), 1)
    assert calls == [0, 0.25, 0.5, 0.75]
    for value, x in zip(out, init, strict=True):
        torch.testing.assert_close(value, 2 * x + 3.75)


def test_assignment_is_fixed_for_whole_clip_and_counts_two_changed_ids() -> None:
    t = np.tile(np.array([0.0, 2.0, 4.0, 8.0])[None, :, None], (4, 1, 3))
    p = t[:, [1, 0, 2, 3]].copy()
    p[2, :2] = t[2, :2]
    p[3, 3] = 100
    valid: np.ndarray = np.ones((4, 4), bool)
    valid[3, 3] = False
    order, changes = correspondence(p, t, valid)
    assert order == [1, 0, 2, 3]
    assert changes.tolist() == [2, 2, 0, 0]


def test_masked_pa_excludes_mirrors_and_degenerate_frames(
    rng: np.random.Generator,
) -> None:
    pred = rng.normal(size=(3, 17, 3))
    truth = pred[:, :, [1, 2, 0]] * 4 + [1, 2, 3]
    truth[1, :, 0] *= -1
    valid: np.ndarray = np.ones((3, 17), bool)
    valid[2, 2:] = False
    valid[:, 5] = False
    truth[:, 5] = np.nan
    errors = pa_errors(pred, truth, valid)
    assert np.nanmax(errors[0]) < 1e-12 and np.nanmean(errors[1]) > 1
    assert np.isnan(errors[2]).all() and np.isnan(errors[:, 5]).all()


def test_metric_units_masks_reprojection_and_strata() -> None:
    valid: np.ndarray = np.ones((4, 4), bool)
    valid[2, 3] = False
    truth = Motion(
        np.zeros((4, 3)),
        np.zeros((4, 4, 3)),
        np.tile(np.eye(3), (4, 4, 1, 1)),
        np.zeros((4, 4, 22, 3)),
        np.zeros((4, 4, 17, 3)),
    )
    teacher = dict(
        ball_weight=np.array([1, 1, 1, 0]),
        player_smpl_valid=valid,
        player_kp_3d=truth.coco,
        player_kp_3d_vis=np.ones((4, 4, 17), bool),
        body_camera_matches=np.array([True, False, False, False]),
    )
    table = dict(
        frame=np.arange(4),
        K=np.diag([100.0, 100.0, 1.0]),
        R=np.eye(3),
        t=np.array([0.0, 0.0, 10.0]),
    )
    example = Example(dict(clip="a", camera="cam1"), table, teacher, torch.empty(0))
    pred = Motion(
        truth.ball.copy(),
        truth.pelvis.copy(),
        np.tile([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], (4, 4, 1, 1)),
        truth.relative.copy(),
        truth.coco.copy(),
    )
    pred.ball[:, 0] = [0, 1, 4, 400]
    pred.pelvis[:, 0, 0] = 1
    pred.pelvis[2, 3] = 900
    pred.relative[:, :, 1, 0] = 0.022
    pred.coco[..., 2] = 0.1
    result = score(example, truth, pred)
    metrics = result["metrics"]
    assert metrics["ball_m"] == pytest.approx(5 / 3)
    assert metrics["ball_m_p90"] == pytest.approx(3.4)
    assert metrics["ball_px"] == pytest.approx(50 / 3)
    assert metrics["ball_max_mps"] == 90 and metrics["ball_over_70_fraction"] == 0.5
    assert metrics["pelvis_m"] == pytest.approx(4 / 15)
    assert metrics["orientation_deg"] == 90
    assert metrics["mpjpe_mm"] == pytest.approx(1)
    assert metrics["coco17_mm"] == pytest.approx(100)
    assert metrics["player_coverage"] == 15 / 16
    assert (
        result["body_match"]["pelvis_m"] == 1 and result["body_other"]["pelvis_m"] == 0
    )


def test_clips_weighted_equally_even_with_missing_body_match() -> None:
    rows = [
        dict(clip=c, body_match={} if x is None else dict(pelvis_m=x))
        for c, x in [("a", 1), ("a", 3), ("b", 10), ("b", None)]
    ]
    out = aggregate(rows, "body_match")
    assert out["mean"]["pelvis_m"] == 6 and out["views"] == 3
