"""Regression and numerical contracts for the variable-resolution experiments."""

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.evaluation.metrics import acceleration
from src.tasks.mono_scene_fm.evaluation.probe import cell_ids, errors, pixels, summarize
from src.tasks.mono_scene_fm.models.state import noise
from src.tasks.mono_scene_fm.models.transformer import Velocity, pack_cells
from src.tasks.mono_scene_fm.training.temporal import temporal_loss, train_rms


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "e003c",
            [
                0.1950387954711914,
                0.11859121918678284,
                -1.299569845199585,
                0.8844327926635742,
                0.2230786681175232,
                -0.7430248856544495,
                -0.7143371105194092,
                0.18670016527175903,
                -1.0331523418426514,
            ],
        ),
        (
            "e004-27b-fm",
            [
                -0.5441865921020508,
                -1.2743393182754517,
                -0.009491920471191406,
                1.039980411529541,
                -0.203696146607399,
                -0.07795128226280212,
                0.3063419759273529,
                0.12685626745224,
                0.605159342288971,
            ],
        ),
        (
            "e004-4b-diffusion",
            [
                -0.6371757984161377,
                -0.117978036403656,
                -0.7170896530151367,
                -0.6427432298660278,
                -0.9292864799499512,
                -0.851428747177124,
                0.6076923608779907,
                -0.5635708570480347,
                0.08216264843940735,
            ],
        ),
    ],
)
def test_seeded_qwen_against_5209e9647(name, expected) -> None:
    # CPU reference from the unmodified revision, including the odd tail.
    cfg = experiments()[name].model_copy(update=dict(width=16, heads=2, layers=1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        model = Velocity(cfg).eval()
        rng = torch.Generator().manual_seed(0)
        features = torch.randn(2, 14, 24, cfg.feature_dims[0], generator=rng).bfloat16()
        state = noise(3, rng)
        out = model(state, torch.tensor(0.35), model.condition(features, 3))
        torch.testing.assert_close(
            out.ball.flatten(), torch.tensor(expected), atol=2e-6, rtol=2e-6
        )


@pytest.mark.parametrize("kind", ["dinov3", "vjepa", "da3", "concat"])
@pytest.mark.parametrize("pack", [True, False])
def test_grid_and_time_alignment(kind, pack) -> None:
    cfg = experiments()[f"e005-{kind}-fm"]
    src = tuple(s.model_copy(update={"dim": j + 2}) for j, s in enumerate(cfg.features))
    cfg = cfg.model_copy(
        update=dict(features=src, width=16, heads=2, layers=1, pack_2x2=pack)
    )
    m = Velocity(cfg).eval()
    grids = tuple(torch.randn(s.shape(3)) for s in src)
    cond = m.condition(grids, 3)
    h, w = cfg.grid
    assert cond.visual.shape == (
        (3 if min(cfg.strides) == 1 else 2),
        h * w // (4 if pack else 1),
        16,
    )
    parts = []
    for grid, stride in zip(grids, cfg.strides, strict=True):
        if pack:
            grid = torch.cat(
                [grid[:, y::2, x::2] for y in range(2) for x in range(2)], -1
            )
        if stride != min(cfg.strides):
            grid = grid[[0, 0, 1]]
        parts.append(grid)
    ref = m.visual(torch.cat(parts, dim=-1).flatten(1, 2)) + m.grid
    torch.testing.assert_close(cond.visual, ref)
    q = torch.randn(3, 5, 16)
    base = m.layers[0].attend_video(m.layers[0].cross, q, cond)
    for j, grid in enumerate(grids):
        changed = list(grids)
        changed[j] = grid.clone()
        changed[j][0] += 10.0
        result = m.layers[0].attend_video(
            m.layers[0].cross, q, m.condition(tuple(changed), 3)
        )
        step = cfg.strides[j]
        assert torch.equal(result[step:], base[step:])
        assert all(not torch.allclose(result[k], base[k]) for k in range(step))
    base.sum().backward()
    assert m.visual.weight.grad.isfinite().all()
    with pytest.raises(ValueError, match="grids"):
        m.condition((grids[0][:-1], *grids[1:]), 3)
    with pytest.raises(ValueError, match="grids"):
        m.condition((grids[0].transpose(1, 2), *grids[1:]), 3)


def test_spatial_packing_order_and_mixed_grid_rejection() -> None:
    x = torch.arange(2 * 4 * 2).view(1, 2, 4, 2)
    assert pack_cells(x).flatten().tolist() == [
        0,
        1,
        2,
        3,
        8,
        9,
        10,
        11,
        4,
        5,
        6,
        7,
        12,
        13,
        14,
        15,
    ]
    c = experiments()
    cfg = c["e005-concat-fm"]
    with pytest.raises(ValueError, match="matching spatial"):
        FlowConfig.model_validate(
            dict(
                cfg.model_dump(),
                features=(cfg.features[0], c["e005-da3-fm"].features[0]),
            )
        )


def test_temporal_differences_and_huber_by_hand() -> None:
    x = (
        torch.tensor([0.0, 1.0, 4.0, 100.0, 7.0, 9.0])
        .view(-1, 1, 1)
        .expand(-1, 1, 135)
        .clone()
    )
    x[..., 3:9] *= 2
    x[..., 9:] *= 3
    w = torch.tensor([1, 1, 1, 0, 1, 1]).view(-1, 1)
    # Allowed increments are 1,3,2. Only the first triple survives.
    rms = train_rms([(x, w)])
    torch.testing.assert_close(
        rms, torch.tensor([[(14 / 3) ** 0.5], [2.0]]) * torch.tensor([[1.0, 2.0, 3.0]])
    )
    x.requires_grad_(True)
    terms = temporal_loss(x, w, torch.ones_like(rms))
    assert terms["delta1_pelvis"].item() == pytest.approx((0.5 + 2.5 + 1.5) / 3)
    assert terms["delta1_root"].item() == pytest.approx(3.5)
    assert terms["delta2_body"].item() == pytest.approx(5.5)
    assert torch.stack(list(terms.values())).mean().item() == pytest.approx(3.5)
    sum(terms.values()).backward()
    assert not x.grad[3].any() and x.grad.isfinite().all()
    assert not any(temporal_loss(x, w * 0, rms).values())
    with pytest.raises(ValueError, match="triples"):
        train_rms([(x.detach(), w * 0)])


def test_world_acceleration_mm_and_ratio_ignore_invalid_triples() -> None:
    x = np.zeros((5, 2, 3))
    x[2, :, 0] = 0.002
    p: np.ndarray = x * 3
    p[-1, 0] = 50
    valid: np.ndarray = np.ones((5, 2), bool)
    valid[3:] = False
    assert acceleration(p, x, valid, "pelvis") == pytest.approx(
        {"pelvis_accel_mm": 4.0, "pelvis_accel_ratio": 3.0}
    )
    assert acceleration(p, x * 0, valid, "pelvis")["pelvis_accel_ratio"] is None
    valid[1] = False
    assert acceleration(p, x, valid, "pelvis") == {
        "pelvis_accel_mm": None,
        "pelvis_accel_ratio": None,
    }


def test_probe_peaks_use_pixels_and_one_to_one_matches() -> None:
    for grid in ((14, 24), (28, 48), (32, 54)):
        centers = pixels(grid)
        np.testing.assert_array_equal(cell_ids(centers, grid), np.arange(len(centers)))
        scores = np.zeros((1, len(centers)))
        indices = [1, 7, 14, 23]
        scores[0, indices] = [3.0, 1.0, 2.0, 4.0]
        xy = centers[indices][None].copy()
        xy[0, 0, 1] += 3.0
        assert errors(scores, xy, centers) == pytest.approx([3.0, 0.0, 0.0, 0.0])
    assert summarize([16, 32, 64, 70]) == dict(
        points=4, median_px=48, within_16px=0.25, within_32px=0.5, within_64px=0.75
    )
