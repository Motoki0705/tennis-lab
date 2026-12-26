"""Actual empty-token FM forward, dropout replay, EMA and control inference."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.generate_dataset.inputs import CAMERAS
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.training import pilot
from src.tasks.mono_scene_fm.training.synthetic import BallExample, ball_loss
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import feedback_body

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def small_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)


def pool() -> list[BallExample]:
    k = torch.tensor([[420.0, 0, 384], [0, 420, 224], [0, 0, 1]])
    camera = torch.column_stack((k, torch.eye(3), torch.tensor([0.0, 0, 20])))
    xyz = torch.arange(15).view(5, 3).float() / 10
    points = torch.tensor(
        [
            [300.0, 220, 0.75, 1],
            [320.0, 210, 0.88, 1],
            [0.0, 0.0, 0.0, 0.0],
            [340.0, 210, 0.6, 1],
            [350.0, 215, 0.9, 1],
        ]
    )
    return [
        BallExample(
            name, xyz, torch.tensor([False, True, True, True, False]), camera, points
        )
        for name in CAMERAS
    ]


def tiny(ball_ray=False):
    return pilot.config(ball_ray=ball_ray).model_copy(
        update=dict(
            width=32,
            heads=2,
            layers=1,
            steps=2,
            updates=3,
            warmup_updates=1,
            checkpoint_every=1,
        )
    )


def test_ignored_teacher_and_no_player_gradient() -> None:
    examples = pool()
    stats = pilot.statistics(examples)
    model = Velocity(tiny()).eval()
    e = examples[0]

    def loss(sample: BallExample):
        return ball_loss(
            model, sample, stats, torch.Generator().manual_seed(21), feedback=True
        )

    changed = e.xyz.clone()
    changed[~e.weight] += 100
    terms = loss(e)
    assert terms == loss(replace(e, xyz=changed))
    assert terms["total"] == terms["ball"] + 0.5 * terms["projection_ball"]
    terms["total"].backward()
    assert model.outputs[0].weight.grad.abs().sum() > 0
    assert model.detection.weight.grad.abs().sum() > 0
    assert model.empty_video.grad.abs().sum() > 0
    assert model.ball_error.weight.grad.abs().sum() > 0
    for layer in (*model.inputs[1:], *model.outputs[1:], model.pose, model.error):
        assert layer.weight.grad is None or not layer.weight.grad.any()


@pytest.mark.parametrize("ball_ray", [False, True])
def test_resume_and_full_length_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ball_ray: bool
) -> None:
    examples = pool()
    base = tmp_path / "train"
    cfg = tiny(ball_ray)
    reference = pilot.train(examples, "dataset", base, CPU, Path("ckpt"), cfg=cfg)
    with pytest.raises(ValueError, match="Incompatible"):
        pilot._restore(reference, tiny(not ball_ray), CPU)
    resumed = pilot.train(
        examples,
        "dataset",
        tmp_path / "resume",
        CPU,
        Path("ckpt"),
        cfg=cfg,
        resume=base / "step-1.pt",
    )
    a, b = (torch.load(p, weights_only=True) for p in (reference, resumed))
    for key in ("model", "ema", "optimizer", "scheduler", "rng", "dropout"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="resume"):
        pilot.train(
            examples,
            "other",
            tmp_path / "bad",
            CPU,
            Path("ckpt"),
            cfg=cfg,
            resume=base / "step-1.pt",
        )
    example = examples[0]
    camera = example.camera.numpy()
    view = dict(K=camera[:, :3], R=camera[:, 3:6], t=camera[:, 6])
    teacher = dict(ball_3d=example.xyz.numpy(), ball_weight=example.weight.numpy())
    monkeypatch.setattr(
        pilot,
        "config",
        lambda *, ball_ray: cfg.model_copy(update={"ball_ray": ball_ray}),
    )
    monkeypatch.setattr(
        pilot,
        "train_views",
        lambda *_: [
            (dict(clip="a", camera=name), view, example.points.numpy(), teacher)
            for name in CAMERAS
        ],
    )
    predict = pilot.generate
    inputs = []

    def record(*args, **kwargs):
        assert args[2] is None and args[3] == 5 and not any(kwargs["player_slots"])
        inputs.append(kwargs["ball_2d"].numpy())
        return predict(*args, **kwargs)

    monkeypatch.setattr(pilot, "generate", record)
    with pytest.raises(ValueError, match="final EMA"):
        pilot.score(
            base / "step-1.pt", tmp_path, tmp_path, CPU, Path("ckpt"), ball_ray=ball_ray
        )
    result = pilot.score(
        resumed, tmp_path, tmp_path, CPU, Path("ckpt"), ball_ray=ball_ray
    )
    assert result.get("ball_ray", False) is ball_ray
    assert (
        len(inputs) == 8
        and np.array_equal(inputs[0], example.points.numpy())
        and np.array_equal(inputs[0], inputs[1][::-1])
    )
    assert result["split"] == "train" and result["ball_m"] != result["reverse_ball_m"]
