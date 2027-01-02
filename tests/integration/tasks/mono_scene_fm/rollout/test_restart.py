"""A run of E038 that goes on from one of its checkpoints."""

from pathlib import Path

import pytest
import torch

from src.tasks.mono_scene_fm.rollout.gradients import from_checkpoint
from src.tasks.mono_scene_fm.training.saving import LOG
from src.utils.io import read_jsonl
from tests.support.tasks.mono_scene_fm.rollout import (
    MarkedRenderer,
    decided,
    small_run,
    tiny,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU

UPDATES, STOP = 20, 15


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """Stops for a checkpoint where the drawings have begun."""
    cfg = decided(tiny(visual=0.9, checkpoint_every=5, validate_every=10))
    root = tmp_path_factory.mktemp("whole")
    small_run(cfg, root, MarkedRenderer())
    return cfg, root


def checkpoint(root: Path, step: int) -> Path:
    found = [
        path
        for path in root.rglob("*.ckpt")
        if torch.load(path, map_location="cpu", weights_only=True)["step"] == step
    ]
    return found[0]


def rows(root: Path) -> list[dict]:
    """Without what a clock or the machine says."""
    return [
        {k: r[k] for k in ("step", "draws", "calls", "train", "grad_norm_before_clip")}
        for r in read_jsonl(root / LOG)
    ]


def test_a_restart_ends_bit_for_bit_like_a_run_without_a_stop(whole, tmp_path):
    cfg, root = whole
    torch.rand(3)  # not a part of the run
    small_run(cfg, tmp_path, MarkedRenderer(), resume=checkpoint(root, STOP))
    assert rows(tmp_path) == rows(root)[STOP:]
    assert any(d["visual"] for r in rows(tmp_path) for d in r["draws"])
    a, b = (
        torch.load(checkpoint(x, UPDATES), map_location="cpu", weights_only=True)
        for x in (root, tmp_path)
    )
    assert a["config"] == b["config"] == cfg.record()
    for name, value in a["model"].items():
        assert torch.equal(value, b["model"][name]), name


def test_the_gradients_are_measured_with_the_averaged_weights(whole):
    cfg, root = whole
    path = checkpoint(root, STOP)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    data = saved["dataset"]
    network, _, about = from_checkpoint(path, cfg, data, CPU, STOP)
    averages = saved["averages"][str(cfg.scored_ema)]
    for name, value in network.state_dict().items():
        assert torch.equal(value, averages[name]), name
    assert all(p.requires_grad for p in network.parameters())
    assert about["step"] == STOP
    with pytest.raises(ValueError, match="Update 15, not 20"):
        from_checkpoint(path, cfg, data, CPU, UPDATES)
    other = cfg.model_copy(update=dict(nll_weight=5.0))
    with pytest.raises(ValueError, match="another \\['config'\\]"):
        from_checkpoint(path, other, data, CPU, STOP)
