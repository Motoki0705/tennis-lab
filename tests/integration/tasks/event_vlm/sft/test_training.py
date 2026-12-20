import random
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.base.training.random_state import (
    capture_random_state,
)
from src.tasks.event_vlm.sft.adapters import EncodedChat
from src.tasks.event_vlm.sft.training.batches import collate_chats
from src.tasks.event_vlm.sft.training.checkpoint import (
    ADAPTER_WEIGHTS,
    read_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from src.tasks.event_vlm.sft.training.config import TrainingConfig
from src.tasks.event_vlm.sft.training.loop import (
    epoch_order,
    make_optimizer,
    train_update,
)
from src.tasks.event_vlm.sft.training.model import merge_adapter
from tests.support.tasks.event_vlm.sft.training_fixtures import (
    _encoded,
    _TinyAdapter,
)
from tests.support.tasks.event_vlm.sft.training_fixtures import (
    isolated_random_state as isolated_random_state,
)


def _toy_encoded(index: int) -> EncodedChat:
    first = random.randrange(8)
    second = int(np.random.randint(8))
    return _encoded(
        index,
        [first, second, index, 5, 6, 7],
        [-100, -100, -100, 5, 6, -100],
        float(index),
    )


def test_checkpoint_restores_optimizer_scheduler_and_next_update(
    tmp_path: Path, isolated_random_state: None
) -> None:
    config_file = Path("src/tasks/event_vlm/sft/training/m4-a1.json")
    cfg = TrainingConfig.model_validate_json(config_file.read_bytes()).model_copy(
        update={"learning_rate": 0.1}
    )
    device = torch.device("cpu")
    model = _TinyAdapter()
    optimizer, scheduler = make_optimizer(model, cfg, 4)
    batches = epoch_order(3, cfg.seed, epoch=0)
    for _ in range(2):
        train_update(
            model,
            optimizer,
            scheduler,
            [collate_chats([_toy_encoded(i) for i in batches[:2]], pad_token_id=0)],
            device,
        )
    checkpoint = tmp_path / "step-000002"
    identity = {
        "settings": cfg.model_dump(),
        "backend": "cpu",
        "model": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    }
    expected_rng = capture_random_state()
    save_checkpoint(checkpoint, model, optimizer, scheduler, identity, {"step": 2})
    expected_lr = scheduler.get_last_lr()
    expected = train_update(
        model,
        optimizer,
        scheduler,
        [collate_chats([_toy_encoded(i) for i in batches[2:]], pad_token_id=0)],
        device,
    )

    # Constructing a fresh model and advancing each generator changes the RNGs.
    random.random()
    np.random.random()
    restarted = _TinyAdapter()
    resumed_optimizer, resumed_scheduler = make_optimizer(restarted, cfg, 4)
    assert read_checkpoint(checkpoint, identity) == {"step": 2}
    restarted.load_state_dict(load_file(checkpoint / ADAPTER_WEIGHTS))
    restore_training_state(checkpoint, resumed_optimizer, resumed_scheduler)
    resumed_rng = capture_random_state()
    assert resumed_rng["python"] == expected_rng["python"]
    assert resumed_rng["numpy"] == expected_rng["numpy"]
    assert torch.equal(resumed_rng["torch"], expected_rng["torch"])
    assert resumed_scheduler.get_last_lr() == expected_lr
    resumed = train_update(
        restarted,
        resumed_optimizer,
        resumed_scheduler,
        [collate_chats([_toy_encoded(i) for i in batches[2:]], pad_token_id=0)],
        device,
    )
    assert resumed == expected
    torch.testing.assert_close(
        restarted.state_dict(), model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        resumed_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0
    )
    assert resumed_scheduler.state_dict() == scheduler.state_dict()

    with pytest.raises(ValueError, match="does not match"):
        read_checkpoint(checkpoint, {**identity, "backend": "changed"})
    checkpoint_sha256 = sha256_file(checkpoint / "checkpoint.json")
    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match="does not match the pinned M2"):
        merge_adapter("M2", tmp_path, checkpoint, checkpoint_sha256, merged)
    (checkpoint / ADAPTER_WEIGHTS).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        read_checkpoint(checkpoint, identity)
    with pytest.raises(ValueError, match="SHA-256"):
        merge_adapter("M4", tmp_path, checkpoint, checkpoint_sha256, merged)
    assert not merged.exists()
