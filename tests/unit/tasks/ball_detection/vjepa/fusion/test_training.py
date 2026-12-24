"""Two independent arms on one batch, and the rule that fixes the number of updates."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE
from src.tasks.ball_detection.vjepa.fusion.cnn import FrozenCNN
from src.tasks.ball_detection.vjepa.fusion.data import FrameBatch
from src.tasks.ball_detection.vjepa.fusion.decoder import (
    ARMS,
    CNN,
    FUSION,
    AdapterConfig,
    arm_logits,
    build_arms,
)
from src.tasks.ball_detection.vjepa.fusion.training import (
    ArmTrainer,
    Budget,
    FusionConfig,
    train_update,
)
from src.utils.data.heatmaps import heatmaps_to_argmax
from tests.support.tasks.ball_detection.fusion import scene_detector
from tests.support.tasks.ball_detection.vjepa import readable_ball

CPU = torch.device("cpu")
IMAGE, GRID = (96, 160), (6, 10)
CONFIG = FusionConfig(seed=42, updates=4, batch_frames=8, microbatch_frames=4, buffer_pairs=16)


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


def frames(cnn: FrozenCNN, seed: int, count: int) -> tuple[FrameBatch, np.ndarray]:
    """Every frame has a ball that only the V-JEPA features show; the CNN levels are the same everywhere."""
    xy, features = readable_ball(seed, frames=count)
    index = torch.arange(count)
    generator = torch.Generator().manual_seed(0)
    levels = tuple(torch.randn(shape, generator=generator).expand(count, *shape) for shape in cnn.level_shapes)
    uv = torch.from_numpy(xy / (np.array(SOURCE_SIZE) - 1)).float()
    return FrameBatch(tuple(x.to(torch.bfloat16) for x in levels), features.to(torch.bfloat16)[index // 2], index % 2, uv), xy


def trained(cnn: FrozenCNN, names: tuple[str, ...], config: FusionConfig = CONFIG) -> dict[str, dict]:
    """Weights after four updates of the named arms alone or together."""
    torch.manual_seed(7)
    arms = build_arms(cnn, AdapterConfig(GRID, 16, 8))
    batch, _ = frames(cnn, 1, 8)
    trainers = [ArmTrainer(name, arms[name], config) for name in names]
    for update in range(config.updates):
        row = train_update(trainers, batch, config, update, CPU)
        assert {name for name in ARMS if f"{name}_loss" in row} == set(names)
    return {name: deepcopy(arms[name].state_dict()) for name in names}


def same(left: dict, right: dict) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def test_neither_arm_changes_what_the_other_one_learns(cnn):
    before = {key: value.clone() for key, value in cnn.detector.state_dict().items()}
    together = trained(cnn, ARMS)
    assert same(together[CNN], trained(cnn, (CNN,))[CNN])
    assert same(together[FUSION], trained(cnn, (FUSION,))[FUSION])
    # A hundred times the rate of the adapter must not reach the arm without it.
    louder = trained(cnn, ARMS, replace(CONFIG, adapter_learning_rate=3e-2))
    assert same(together[CNN], louder[CNN]) and not same(together[FUSION], louder[FUSION])
    # The two arms did learn, and differently, while the detector stayed as it was.
    decoder = "decoder.projections.0.0.weight"
    assert not torch.equal(together[CNN][decoder], before[decoder])
    assert not torch.equal(together[CNN][decoder], together[FUSION][decoder])
    assert same(cnn.detector.state_dict(), before)


def test_microbatches_give_the_gradient_of_the_whole_batch(cnn):
    """The loss of an update is the mean over its frames, whatever the split."""
    batch, _ = frames(cnn, 1, 8)
    gradients = []
    for size in (4, 8):
        torch.manual_seed(7)
        trainer = ArmTrainer(FUSION, build_arms(cnn, AdapterConfig(GRID, 16, 8))[FUSION], CONFIG)
        trainer.start()
        for part in batch.split(size):
            trainer.backward(part, 8, CPU)
        gradients.append(torch.cat([p.grad.flatten() for p in trainer.arm.parameters() if p.grad is not None]))
    torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-4, atol=1e-8)


def test_the_vjepa_arm_reads_a_ball_that_the_cnn_does_not_show(cnn):
    config = FusionConfig(seed=42, updates=200, batch_frames=16, microbatch_frames=16, buffer_pairs=16,
                          decoder_learning_rate=1e-2, adapter_learning_rate=3e-2, sigma_ratio=0.06)
    torch.manual_seed(0)
    arm = build_arms(cnn, AdapterConfig(GRID, 16, 32))[FUSION]
    trainer = ArmTrainer(FUSION, arm, config)
    for update in range(config.updates):
        train_update([trainer], frames(cnn, 100 + update, 16)[0], config, update, CPU)
    batch, xy = frames(cnn, 1, 64)
    other, _ = frames(cnn, 2, 64)

    def error(saved: torch.Tensor, second: torch.Tensor) -> float:
        with torch.no_grad():
            uv, _ = heatmaps_to_argmax(arm_logits(arm, batch.levels, saved, second, CPU)[None].sigmoid())
        return float(np.median(np.linalg.norm(uv[0].numpy() * (np.array(SOURCE_SIZE) - 1) - xy, axis=1)))

    # A V-JEPA cell is 192 x 180 source px. The points of the two frames are unrelated.
    assert error(batch.saved, batch.second) < 150
    assert error(other.saved, batch.second) > 450 and error(batch.saved, 1 - batch.second) > 450


def test_the_budget_rule_takes_the_smaller_number_of_updates():
    budget = Budget(uses_per_point=10, seconds=4700)
    # 38,744 points in batches of 128: 3,027 updates use every point ten times on average.
    assert budget.updates(points=38744, batch=128, start_up=300, per_update=1.0) == dict(
        updates_for_uses=3027, updates_in_time=4400, updates_by_rule=3027
    )
    assert budget.updates(points=38744, batch=128, start_up=300, per_update=2.5)["updates_by_rule"] == 1760


def test_the_schedule_scales_with_the_number_of_updates():
    config = replace(CONFIG, updates=1000)
    scale = [config.lr_scale(update) for update in range(1000)]
    assert scale[0] == pytest.approx(1 / 50) and scale[49] == scale[50] == 1.0
    assert scale[-1] == pytest.approx(0.01) and (np.diff(scale[50:]) < 0).all()


@pytest.mark.parametrize("changes", [
    dict(microbatch_frames=3), dict(buffer_pairs=7), dict(updates=0), dict(warmup_ratio=1.0),
    dict(adapter_learning_rate=0.0), dict(gradient_clip=float("nan")),
])
def test_an_impossible_recipe_is_refused(changes):
    with pytest.raises(ValueError):
        replace(CONFIG, **changes)
