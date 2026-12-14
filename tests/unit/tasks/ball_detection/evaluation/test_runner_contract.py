"""Single-authority Ball evaluation manifest execution contract."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from src.tasks.ball_detection.configuration import validate_manifest_boundary
from src.tasks.ball_detection.evaluation.runner import EvaluationPipeline
from src.utils.configuration import ConfigurationError


def test_pipeline_requires_manifest_and_evaluator_without_overrides() -> None:
    signature = inspect.signature(EvaluationPipeline)

    assert tuple(signature.parameters) == ("manifest", "evaluator")
    assert signature.parameters["evaluator"].default is inspect.Parameter.empty


@pytest.mark.parametrize("old_key", ["output_dir", "resume", "fail_fast", "device"])
def test_manifest_cli_rejects_old_nullable_override_keys(old_key: str) -> None:
    config = OmegaConf.create(
        {
            "paths": {
                "project_root": ".",
                "data_root": "data",
                "checkpoint_root": "ckpt",
                "artifact_root": "artifacts",
                "output_root": "outputs",
                "cache_root": ".cache",
                "external_asset_root": "third_party",
            },
            "manifest_path": "manifest.yaml",
            old_key: None,
        }
    )

    with pytest.raises(ConfigurationError):
        validate_manifest_boundary(config)


def test_bad_dataset_fingerprint_is_a_failed_job_and_never_reused(tmp_path: Path) -> None:
    from dataclasses import replace

    from src.tasks.ball_detection.configuration import BallRuntimePaths
    from src.tasks.ball_detection.evaluation.contracts import (
        DatasetSpec,
        EvaluationManifest,
        MetricsSpec,
        ModelSpec,
        PerformanceSpec,
    )
    from tests.support.tasks.ball_detection.training_data import (
        tracknet,
        training_config,
    )

    tracknet(tmp_path, ["val"], ["observed", "observed"])
    (tmp_path / "incomplete").mkdir()
    resolver = BallRuntimePaths.from_config(training_config(tmp_path)).resolver
    datasets = {
        name: DatasetSpec(name, "rgb_sequence", ("val",), {
            "datasets": [dict(name="tracknet", root=root)], "train_sampling": None,
        })
        for name, root in (("bad", "incomplete"), ("good", "ball_detection/tracknet"))
    }
    model = ModelSpec("model", "full-strategy", tmp_path / "model.ckpt", "conv_next_unet",
                      tuple(datasets), True, True, False)
    out = tmp_path / "results"
    manifest = EvaluationManifest(
        "ball_detection_evaluation_manifest_v1", out, "cpu", True, False,
        MetricsSpec(.5, 4., 3, 1, False), PerformanceSpec(0, None), datasets, (model,), resolver,
    )
    calls = []

    class Evaluator:
        def evaluate(self, *, dataset: DatasetSpec, **kwargs: Any) -> dict[str, Any]:
            calls.append(dataset.id)
            return dict(
                metrics=dict(aggregate=dict(precision=1., recall=1., f1=1., mean_distance_px=0., negative_frame_fpr=0.)),
                performance=dict(throughput_frames_per_second=1., latency_ms_per_batch=1., peak_vram_mb=0.),
            )

    evaluator = Evaluator()
    assert EvaluationPipeline(manifest, evaluator=evaluator).run() == dict(jobs=2, executed=2, reused=0, failed=1)
    failure = json.loads((out / "results/model--bad--val.json").read_text())
    assert failure["status"] == "failed" and "hashes.json" in failure["error"]["message"]
    summary = json.loads((out / "summary.json").read_text())
    assert [r["status"] for r in summary["results"]] == ["failed", "success"]
    assert "model--bad--val" in (out / "comparison.md").read_text()
    assert EvaluationPipeline(manifest, evaluator=evaluator).run() == dict(jobs=2, executed=1, reused=1, failed=1)
    strict = replace(manifest, fail_fast=True, output_dir=tmp_path / "strict")
    with pytest.raises(ValueError, match="hashes.json"):
        EvaluationPipeline(strict, evaluator=evaluator).run()
    assert json.loads((strict.output_dir / "summary.json").read_text())["failed_jobs"] == 1
    assert calls == ["good"]
    unsafe = replace(manifest, output_dir=tmp_path / "ball_detection/tracknet/report")
    with pytest.raises(ValueError, match="outside.*dataset"):
        EvaluationPipeline(unsafe, evaluator=evaluator).run()
    assert not unsafe.output_dir.exists()
