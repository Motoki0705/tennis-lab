from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
    write_document,
)
from src.tasks.player_detection.annotation.contracts import (
    DinoCheckpointSpec,
    DinoInferenceConfig,
)
from src.tasks.player_detection.annotation.inference import (
    DinoPredictor,
)
from tests.support.tasks.player_proposals import example


def test_export_pairing_and_repository_revision_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = example(tmp_path)
    repository = fixture.layout.repository / "third_party/DINO"
    repository.mkdir(parents=True)
    for command in (
        ("git", "init", "-q"),
        (
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        ),
    ):
        subprocess.run(command, cwd=repository, check=True)
    revision = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    spec = write_document(
        fixture.layout,
        fixture.layout.path("campaigns", "inputs", "spec.json"),
        DinoCheckpointSpec(repository_commit=revision, epoch=3, global_step=20),
    )
    context = fixture.context.model_copy(
        update={
            "model": fixture.context.model.model_copy(update={"configuration": spec})
        }
    )
    config = read_document(fixture.layout, context.configuration, DinoInferenceConfig)

    class Detector:
        mismatch = False
        unloaded = 0

        def __init__(self, checkpoint: Path, repo: Path, **kwargs: object) -> None:
            assert (
                checkpoint
                == fixture.layout.artifact_path(context.model.inference_weights)
                and repo == repository
            )
            assert kwargs == {
                "device": "cuda",
                "confidence": 0.7,
                "short_side": 32,
                "max_long_side": 64,
            }
            self.checkpoint_info = SimpleNamespace(
                source_checkpoint_sha256="f" * 64
                if self.mismatch
                else context.model.training_weights.digest,
                epoch=3,
                global_step=20,
            )

        def load(self) -> None:
            pass

        def unload(self) -> None:
            type(self).unloaded += 1

    monkeypatch.setattr(
        "src.tasks.player_detection.inference.DinoPlayerDetector", Detector
    )
    predictor = DinoPredictor(fixture.layout, context, config)
    predictor.close()
    assert Detector.unloaded == 1
    Detector.mismatch = True
    with pytest.raises(ValueError, match="training checkpoint"):
        DinoPredictor(fixture.layout, context, config)
    assert Detector.unloaded == 2
    bad_spec = write_document(
        fixture.layout,
        fixture.layout.path("campaigns", "inputs", "wrong-spec.json"),
        DinoCheckpointSpec(repository_commit="a" * 40, epoch=3, global_step=20),
    )
    with pytest.raises(ValueError, match="repository revision"):
        DinoPredictor(
            fixture.layout,
            context.model_copy(
                update={
                    "model": context.model.model_copy(
                        update={"configuration": bad_spec}
                    )
                }
            ),
            config,
        )
