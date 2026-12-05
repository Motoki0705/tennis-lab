"""CPU contract checks for the production checkpoint writer."""

import random

import numpy as np
import pytest
import torch
from checkpoint_io import DirectCheckpointIO
from lightning_fabric.plugins.io import TorchCheckpointIO


def assert_same(left, right):
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for expected, actual in zip(left, right, strict=True):
            assert_same(expected, actual)
    else:
        assert left == right


def test_direct_write_preserves_lightning_checkpoint_contents(tmp_path):
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    model(torch.arange(6, dtype=torch.float32).reshape(2, 3)).sum().backward()
    optimizer.step()
    scheduler.step()
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_states": [optimizer.state_dict()],
        "lr_schedulers": [scheduler.state_dict()],
        "epoch": 0,
        "global_step": 1,
        "rng_state": {
            "python": random.Random(42).getstate(),
            "numpy": np.random.default_rng(42).bit_generator.state,
            "torch": torch.Generator().manual_seed(42).get_state(),
        },
    }
    reference = tmp_path / "standard.ckpt"
    written = tmp_path / "direct.ckpt"
    TorchCheckpointIO().save_checkpoint(payload, reference)
    DirectCheckpointIO().save_checkpoint(payload, written)
    expected = torch.load(reference, map_location="cpu", mmap=True, weights_only=True)
    actual = torch.load(written, map_location="cpu", mmap=True, weights_only=True)
    assert_same(expected, actual)


def test_failed_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "fit.ckpt"
    target.write_bytes(b"complete checkpoint")

    def fail(checkpoint, output):
        output.write(b"incomplete")
        raise OSError("interrupted checkpoint write")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="interrupted checkpoint write"):
        DirectCheckpointIO().save_checkpoint({}, target)
    assert target.read_bytes() == b"complete checkpoint"
    assert list(tmp_path.iterdir()) == [target]
