"""Tiny Lightning state on disk, with no trainer, dataset or GPU."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from src.tasks.base.annotation.artifacts import file_reference
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.player_detection.training.annotation import checkpoints
from src.tasks.player_detection.training.annotation.contracts import RunBinding


@pytest.fixture
def run(tmp_path, monkeypatch):
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    intent = Mock(sha256="a" * 64)
    output = checkpoints.run_root(layout, intent) / "attempt-001"
    directory = checkpoints.checkpoint_directory(output)
    directory.mkdir(parents=True)
    config = {"run": {"resume": None}, "learning_rate": 0.02}
    initial = output / "config.json"
    initial.write_text(json.dumps(config))
    config_ref = file_reference(layout, initial, role="artifact")
    intent.recipe = config_ref
    intent.parent.model.inference_weights = config_ref
    intent.parent.model.sha256 = "b" * 64
    inputs = Mock(total_updates=6)
    inputs.train.manifest = inputs.fixed.validation.manifest = config_ref
    inputs.training.trainer.max_epochs = 2
    inputs.configuration.return_value = config
    inputs.spec.repository_commit = "c" * 40
    monkeypatch.setattr(checkpoints, "resolve_inputs", lambda *_: inputs)
    binding = RunBinding(
        intent_digest=intent.sha256,
        recipe=config_ref,
        initial_weights=config_ref,
        parent_model_digest=intent.parent.model.sha256,
        train_partition=config_ref,
        validation_partition=config_ref,
        initial_configuration=config_ref,
        output=str(output),
        total_updates=6,
        epochs=2,
        repository_commit="c" * 40,
    )
    state = dict(
        annotation_learning=binding.model_dump(mode="json"),
        hyper_parameters={"config": config},
        epoch=0,
        global_step=3,
        optimizer_states=[{"moment": torch.tensor([1.25])}],
        lr_schedulers=[{}],
        loops={},
        state_dict={"weight": torch.tensor([2.0])},
    )
    return SimpleNamespace(
        layout=layout, intent=intent, path=directory / "last.ckpt", state=state
    )


def test_resume_is_pinned_to_old_bytes_even_after_latest_advances(run):
    torch.save(run.state, run.path)
    latest = file_reference(run.layout, run.path, role="artifact")
    with pytest.raises(ValueError, match="frozen latest"):
        checkpoints.validate_resume(run.layout, run.intent, latest)
    frozen = checkpoints.freeze_resume_checkpoint(run.layout, run.intent, latest)
    torch.save(dict(run.state, epoch=1, global_step=6), run.path)
    checkpoints.validate_resume(run.layout, run.intent, frozen)
    restored = torch.load(run.layout.artifact_path(frozen), weights_only=True)
    assert restored["global_step"] == 3
    assert restored["optimizer_states"][0]["moment"].item() == 1.25


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"global_step": 2}, "completed epoch"),
        ({"optimizer_states": []}, "optimizer"),
        ({"lr_schedulers": []}, "schedule"),
        (
            {"hyper_parameters": {"config": {"run": {}, "learning_rate": 0.99}}},
            "configuration changed",
        ),
    ],
)
def test_partial_or_changed_checkpoint_cannot_be_frozen(run, change, reason):
    torch.save({**run.state, **change}, run.path)
    latest = file_reference(run.layout, run.path, role="artifact")
    with pytest.raises(ValueError, match=reason):
        checkpoints.freeze_resume_checkpoint(run.layout, run.intent, latest)
    assert not (run.path.parent / "resume").exists()
