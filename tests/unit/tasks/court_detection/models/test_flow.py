"""Visual feedback routing, fixed memory and the geometry used by Court FM."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from src.tasks.court_detection.configuration import CourtFlowConfig
from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetSpec,
)
from src.tasks.court_detection.model_io.contracts import CourtTrainingCall
from src.tasks.court_detection.models import dinov3_dpt
from src.tasks.court_detection.models.feedback import (
    paint_points,
    pixel_grid,
    project_camera,
    projected_lines,
)
from src.tasks.court_detection.models.flow import CourtFlowModel, FlowState
from tests.unit.tasks.court_detection.models.test_dinov3_dpt import (
    FakeDINOv3,
    _adapter,
    _enabled_model_config,
    _encoder,
)


class _SpatialDINO(FakeDINOv3):
    def __init__(self) -> None:
        super().__init__()
        self.images: list[Tensor] = []

    def forward_features(self, inputs: Tensor) -> dict[str, Tensor]:
        self.images.append(inputs.detach().clone())
        pooled = F.avg_pool2d(inputs, self.patch_size).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": pooled.repeat(1, 1, 3)[:, :, :8]}


@pytest.mark.parametrize(
    ("mode", "views"),
    [("kp", 1), ("line", 1), ("dual", 2), ("none", 0), ("calibration", 1)],
)
def test_feedback_inputs_and_velocity_gradients(
    monkeypatch: pytest.MonkeyPatch, mode: str, views: int
) -> None:
    fake = _SpatialDINO()
    encoder = _encoder(fake)
    monkeypatch.setattr(dinov3_dpt, "build_court_encoder", lambda **kwargs: encoder)
    bundle = CourtTargetBundleSpec(
        {
            "kp": CourtTargetSpec(
                "kp", "kp14", 14, tuple(map(str, range(14))), torch.float32, False
            ),
            "line": CourtTargetSpec("line", "line", 1, ("line",), torch.float32, False),
        }
    )
    flow = CourtFlowConfig.from_mapping({"feedback": mode, "steps": 3, "seed": 17})
    model = CourtFlowModel(replace(_enabled_model_config(), flow=flow), bundle)
    adapter = _adapter(model)
    image = torch.zeros(1, 3, 24, 32)
    call = adapter.prepare_images(image, content_size_hw=torch.tensor([[19, 31]]))
    saved = [x.clone() for x in call.model_args]
    with torch.no_grad():
        pred = model(*call.model_args)
    assert set(pred.dense_logits) == {"kp", "line"}
    assert (pred.pose is not None) == (mode == "calibration")
    assert [len(x) for x in fake.images] == [1] + ([views, views] if views else [])
    assert torch.equal(fake.images[0], image)
    for drawn in fake.images[1:]:
        assert not drawn[:, :, 19:].count_nonzero()
        assert not drawn[:, :, :, 31:].count_nonzero()
        if mode == "dual":
            assert not torch.equal(drawn[0], drawn[1])
    for original, after in zip(saved, call.model_args, strict=True):
        assert torch.equal(original, after)
    with torch.no_grad():
        rerun = model(*call.model_args)
    for head in ("kp", "line"):
        assert torch.equal(rerun.dense_logits[head], pred.dense_logits[head])

    batch = CourtTrainingCall(
        call,
        {
            "kp": {
                "points_xy": torch.rand(1, 14, 1, 2),
                "point_visible": torch.ones(1, 14, 1, dtype=torch.bool),
            },
            "line": torch.rand(1, 1, 24, 32),
        },
        {"image_size": torch.tensor([[24, 32]])},
    )
    _, losses = model.training_estimate(batch, step=0)
    assert ("reprojection" in losses) == (mode == "calibration")
    torch.stack(list(losses.values())).sum().backward()
    missing = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad
        and (param.grad is None or not param.grad.isfinite().all())
    ]
    assert not missing
    branches = [model.point_embedding, model.line_embedding, *model.heads.values()]
    if views:
        branches.extend([*model.fusion, model.cross])
    if pred.pose is not None:
        branches.append(model.pose_head)
    for branch in branches:
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
            for p in branch.parameters()
        ), branch


def test_rings_preserve_crossings_and_line_projection_uses_canonical_camera() -> None:
    image = torch.zeros(1, 3, 61, 81)
    grid = pixel_grid(image)
    xy = torch.tensor([[[16.0, 21.0]]])
    drawn = paint_points(
        image, grid, torch.ones(1, 1, 61, 81, dtype=torch.bool), xy, torch.ones(1, 1)
    )
    assert drawn[0, 0, 21, 18] > 1
    assert drawn[0, 0, 21, 16].abs() < 0.001
    # Vertical view from 10m, f=20px, x to the right and y up. Baseline
    # appears at y=30-2*11.885, left doubles sideline at x=40-2*5.485.
    pose = torch.tensor(
        [[0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, torch.log(torch.tensor(20.0))]]
    )
    projection = project_camera(pose, torch.tensor([[61, 81]]))
    torch.testing.assert_close(
        projection.points_xy[0, 0], torch.tensor([29.03, 6.23]), atol=0.02, rtol=0
    )
    lines = projected_lines(grid, projection)[0, 0]
    assert lines[6, 37] > 0.9 and lines[10, 37] < 0.01
    pose[0, 2] *= -1
    assert not projected_lines(
        grid, project_camera(pose, torch.tensor([[61, 81]]))
    ).count_nonzero()


def test_euler_update_hits_constant_endpoint_after_nonuniform_remaining_fractions() -> (
    None
):
    state = FlowState(torch.tensor([-2.0]), torch.tensor([1.0]))
    target = FlowState(torch.tensor([2.0]), torch.tensor([-1.0]))
    for remaining, expected in zip((4, 3, 2, 1), (-1, 0, 1, 2), strict=True):
        state = state.towards(target, 1 / remaining)
        assert state.xy.item() == pytest.approx(expected, abs=1e-6)
        assert state.line.item() == pytest.approx(-expected / 2, abs=1e-6)
