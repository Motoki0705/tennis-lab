import pytest
import torch

from src.tasks.ball_refiner_3d.configuration.model import ModelConfig
from src.tasks.ball_refiner_3d.inference.clip import predict_normalized
from src.tasks.ball_refiner_3d.model_io.checkpoint import (
    CHECKPOINT_SCHEMA,
    checkpoint_model_config,
    load_checkpoint,
)
from src.tasks.ball_refiner_3d.model_io.contracts import RefinerOutput
from src.tasks.ball_refiner_3d.model_io.factory import build_refiner


def test_each_whole_clip_is_predicted_in_one_forward(monkeypatch):
    model = build_refiner(
        ModelConfig(3, "regression", 16, 1, 2, 0.0, 2, 64, 8, 10000.0, "swiglu", False)
    )
    coordinates = torch.randn(3, 300, 3)
    calls = []

    def predict(_model, coords, missing, *, generator, segment=None):
        calls.append(tuple(coords.shape))
        logits = torch.zeros(*coords.shape[:2], 3)
        return RefinerOutput(coords * 2, logits)

    monkeypatch.setattr(
        "src.tasks.ball_refiner_3d.inference.clip.predict_sequences", predict
    )
    result = predict_normalized(
        model,
        coordinates,
        torch.zeros(3, 300, dtype=torch.bool),
        batch_size=2,
        seed=42,
        clock=None,
    )
    # No temporal windows: two forwards over complete 300-frame sequences.
    assert calls == [(2, 300, 3), (1, 300, 3)]
    torch.testing.assert_close(result.coordinates, coordinates * 2)
    torch.testing.assert_close(result.event_probability, torch.full((3, 300, 3), 0.5))


def test_long_clips_do_not_change_short_predictions():
    model = build_refiner(
        ModelConfig(3, "regression", 16, 1, 2, 0.0, 2, 64, 8, 10000.0, "swiglu", False)
    ).eval()
    torch.manual_seed(0)
    long = torch.randn(1, 900, 3)
    missing = torch.zeros(1, 900, dtype=torch.bool)
    short = model(long[:, :50], missing[:, :50], missing[:, :50]).coordinates
    full = model(long, missing, missing)
    assert torch.isfinite(full.coordinates).all()
    again = model(long[:, :50], missing[:, :50], missing[:, :50]).coordinates
    torch.testing.assert_close(short, again, rtol=0, atol=0)


def test_legacy_checkpoint_does_not_silently_gain_untrained_event_head(tmp_path):
    path = tmp_path / "old.ckpt"
    torch.save({"schema": "ball_refiner.coordinates.v3"}, path)
    with pytest.raises(ValueError, match="event-head checkpoint"):
        load_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize(
    "schema", ["ball_refiner_3d.events.v1", "ball_refiner_3d.events.v2"]
)
def test_legacy_binary_event_checkpoint_is_explicitly_rejected(tmp_path, schema):
    path = tmp_path / "binary.ckpt"
    torch.save(
        {"schema": schema, "model": {"event_head.1.weight": torch.zeros(2, 16)}}, path
    )
    with pytest.raises(ValueError, match="one event channel"):
        load_checkpoint(path, torch.device("cpu"))


def test_three_class_checkpoint_rejects_reordered_event_classes():
    with pytest.raises(ValueError, match="event_classes.*in order"):
        checkpoint_model_config(
            {"schema": CHECKPOINT_SCHEMA, "event_classes": ["bounce", "shot", "net"]}
        )
