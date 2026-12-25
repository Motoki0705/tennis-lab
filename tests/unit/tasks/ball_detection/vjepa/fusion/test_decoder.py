"""Where a V-JEPA cell lands on the CNN levels, and what both arms start from."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from src.tasks.ball_detection.vjepa.fusion.cnn import STRIDES, FrozenCNN
from src.tasks.ball_detection.vjepa.fusion.decoder import (
    ADAPTED_LEVELS,
    ARMS,
    CNN,
    FUSION,
    AdapterConfig,
    arm_logits,
    axis_weights,
    build_arms,
)
from tests.support.tasks.ball_detection.fusion import scene_detector

CPU = torch.device("cpu")
IMAGE, GRID = (72, 128), (4, 6)
SCALE = 1.5  # source pixels per CNN input pixel: 1920x1080 and 1280x720


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """These tensors are tiny; on a busy machine more threads only wait for each other."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def cnn(tmp_path_factory: pytest.TempPathFactory) -> FrozenCNN:
    path = tmp_path_factory.mktemp("cnn") / "detector.pt"
    return FrozenCNN(scene_detector(path, image_size=IMAGE), device=CPU, compile_mode="off")


@pytest.mark.parametrize(("cells", "size", "source"), [(28, 720, 1080), (48, 1280, 1920)])
@pytest.mark.parametrize("stride", [STRIDES[level] for level in ADAPTED_LEVELS])
def test_a_source_position_is_read_at_the_same_place_of_both_grids(cells, size, source, stride):
    # Mean source position under every V-JEPA cell, from ``cells`` samples in each source pixel.
    samples = (np.arange(source * cells) + 0.5) / cells - 0.5
    position = samples.reshape(cells, source).mean(axis=1)
    read = axis_weights(cells, stride, size).double().numpy() @ position
    # Pixel p of the CNN input covers the source pixels [1.5 p, 1.5 (p + 1)).
    expected = (np.arange(0, size, stride) + 0.5) * SCALE - 0.5
    inner = (expected > position[0]) & (expected < position[-1])
    assert inner.sum() >= len(expected) - 2
    np.testing.assert_allclose(read[inner], expected[inner], atol=1e-3)
    np.testing.assert_allclose(read[~inner], expected[~inner].clip(position[0], position[-1]), atol=1e-3)


def test_cell_i_of_every_level_is_centred_on_input_pixel_stride_times_i(cnn):
    """Measured on the encoder itself, without the norms that see the complete frame."""
    encoder = deepcopy(cnn.detector.encoder)
    for module in list(encoder.modules()):
        for name, child in module.named_children():
            if isinstance(child, nn.GroupNorm):
                setattr(module, name, nn.Identity())
    pixels = torch.rand((1, 5, 32, 256, 320), requires_grad=True)
    levels = encoder(pixels)
    for stride, level in zip(STRIDES[:3], levels, strict=False):
        row, column = level.shape[-2] // 2, level.shape[-1] // 2 - 1
        (gradient,) = torch.autograd.grad(level[0, 16, :, row, column].sum(), pixels, retain_graph=True)
        reached = gradient[0].abs().sum((0, 1)) > 0
        for axis, cell in ((1, row), (0, column)):
            seen = reached.any(axis).nonzero()
            assert seen.min() > 0 and seen.max() < reached.shape[1 - axis] - 1  # not cut by the border
            assert (seen.min() + seen.max()).item() / 2 == stride * cell


def inputs(cnn: FrozenCNN, count: int) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    levels = tuple(torch.randn((count, *shape), generator=generator) for shape in cnn.level_shapes)
    saved = torch.randn((count, *GRID, 16), generator=generator).to(torch.bfloat16)
    return levels, saved, torch.arange(count) % 2


def test_both_untrained_arms_give_the_output_of_the_detector(cnn):
    rgb = torch.randint(0, 256, (32, 3, *IMAGE), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = cnn.detector(rgb[None])[0]
        levels = cnn.encode(rgb)
        _, saved, second = inputs(cnn, 32)
        arms = build_arms(cnn, AdapterConfig(GRID, 16, 8))
        assert torch.equal(arm_logits(arms[CNN], levels, None, None, CPU), expected)
        assert torch.equal(arm_logits(arms[FUSION], levels, 50 * saved, second, CPU), expected)
    assert tuple(level.shape[1:] for level in levels) == cnn.level_shapes
    assert expected.std() > 0


def test_the_arms_share_no_parameter_and_only_one_takes_vjepa(cnn):
    arms = build_arms(cnn, AdapterConfig(GRID, 16, 8))
    owned = [{parameter.data_ptr() for parameter in arms[name].parameters()} for name in ARMS]
    frozen = {parameter.data_ptr() for parameter in cnn.detector.parameters()}
    assert not owned[0] & owned[1] and not (owned[0] | owned[1]) & frozen
    assert all(parameter.requires_grad for name in ARMS for parameter in arms[name].parameters())
    assert not any(parameter.requires_grad for parameter in cnn.detector.parameters())
    extra = {name for name, _ in arms[FUSION].named_parameters()} - {name for name, _ in arms[CNN].named_parameters()}
    assert extra and all(name.startswith("adapter.") for name in extra)
    levels, saved, second = inputs(cnn, 4)
    with pytest.raises(ValueError, match="Only the arm with an adapter"):
        arm_logits(arms[CNN], levels, saved, second, CPU)
    with pytest.raises(ValueError, match="Only the arm with an adapter"):
        arm_logits(arms[FUSION], levels, None, None, CPU)
    with pytest.raises(ValueError, match="Only the arm with an adapter"):
        arm_logits(arms[FUSION], levels, saved, None, CPU)


def test_the_two_frames_of_a_time_step_have_their_own_projection(cnn):
    adapter = build_arms(cnn, AdapterConfig(GRID, 16, 8))[FUSION].adapter
    assert adapter is not None
    for output in adapter.outputs:
        channels = output.out_channels // 2
        with torch.no_grad():
            output.bias[:channels], output.bias[channels:] = 1.0, 2.0
    _, saved, _ = inputs(cnn, 3)
    for level, addition in zip(ADAPTED_LEVELS, adapter(saved.float(), torch.tensor([1, 0, 1])), strict=True):
        assert addition.shape == (3, *cnn.level_shapes[level])
        assert [part.unique().tolist() for part in addition] == [[2.0], [1.0], [2.0]]
