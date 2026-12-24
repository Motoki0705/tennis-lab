"""Unit tests for BaseLightningModule pure helpers.

Covers ``_concat_padded`` (time-axis padding), config-driven step estimation,
optimizer/scheduler construction, and test-prediction persistence. Heavy
training (a real ``training_step`` over a model) is deferred to the integration
smoke suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import pytest
import torch
import yaml
from pytorch_lightning.loggers import TensorBoardLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR
from torch.optim.optimizer import Optimizer

from src.tasks.base.training.lightning_module import (
    BaseLightningModule,
    _concat_padded,
)
from src.tasks.base.training.repro import QueueReproDirError
from tests.support.tasks.base.training.lightning_module_fixtures import (
    _config,
    _TinyModule,
)

pytestmark = pytest.mark.unit


def test_enabling_qualitative_logging_requires_renderer(make_training_config) -> None:
    config = make_training_config()
    config["training"]["qualitative_logging"]["enabled"] = True
    with pytest.raises(
        ValueError, match="_TinyModule to implement render_qualitative_samples"
    ):
        _TinyModule(config)


def test_explicit_step_budget_does_not_prefetch_the_resume_loader() -> None:
    module = _TinyModule(_config(max_epochs=4, steps_per_epoch=3))

    class LoaderMustNotBeTouched:
        @property
        def estimated_stepping_batches(self):
            raise AssertionError("scheduler estimation would consume data RNG")

    module._trainer = cast(Any, LoaderMustNotBeTouched())
    assert module._estimate_total_steps() == 12


def test_unimplemented_renderer_raises_when_called_directly(
    make_training_config,
) -> None:
    module = _TinyModule(make_training_config())
    with pytest.raises(NotImplementedError, match="qualitative rendering"):
        module.render_qualitative_samples([], [], Path("unused"), None, 0, 0)


@dataclass(frozen=True)
class _FrozenRuntimeDependency:
    value: int


@dataclass(frozen=True)
class _RuntimeConfig:
    raw: dict[str, object]
    output_dir: Path


class _ModuleWithTypedConfig(BaseLightningModule):
    def __init__(self, config: _RuntimeConfig) -> None:
        super().__init__(config.raw)


class _ModuleWithRuntimeDependency(BaseLightningModule):
    def __init__(
        self,
        config: dict[str, object],
        *,
        dependency: _FrozenRuntimeDependency,
    ) -> None:
        super().__init__(config)
        self.dependency = dependency


class _SchedulerResult(TypedDict):
    interval: str
    scheduler: object


class _OptimizerResult(TypedDict):
    optimizer: Optimizer
    lr_scheduler: _SchedulerResult


def _configure_optimizer(module: _TinyModule) -> _OptimizerResult:
    return cast(_OptimizerResult, module.configure_optimizers())


# ---------------------------------------------------------------------------
# compilation_targets
# ---------------------------------------------------------------------------


def test_hyperparameters_only_capture_serializable_config(tmp_path: Path) -> None:
    module = _ModuleWithRuntimeDependency(
        _config(),
        dependency=_FrozenRuntimeDependency(value=1),
    )
    logger = TensorBoardLogger(save_dir=tmp_path)

    assert set(module.hparams) == {"config"}
    logger.log_hyperparams(cast("dict[str, Any]", dict(module.hparams)))
    logger.save()


def test_hyperparameters_save_raw_config_passed_by_typed_subclass(
    tmp_path: Path,
) -> None:
    config = _config()
    module = _ModuleWithTypedConfig(_RuntimeConfig(config, tmp_path))
    logger = TensorBoardLogger(save_dir=tmp_path)

    assert module.hparams["config"] == config
    logger.log_hyperparams(dict(module.hparams))
    logger.save()
    saved = yaml.safe_load((Path(logger.log_dir) / "hparams.yaml").read_text())
    assert saved["config"]["run"] == config["run"]
    assert saved["config"]["training"]["learning_rate"] == 1.0e-3


def test_compilation_targets_exposes_primary_model() -> None:
    module = _TinyModule(_config())

    assert module.compilation_targets() == {"model": module.model}


def test_compilation_targets_rejects_missing_primary_model() -> None:
    module = BaseLightningModule(_config())

    with pytest.raises(RuntimeError, match="self.model"):
        module.compilation_targets()


def test_cuda_graph_compile_marks_each_outer_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _TinyModule(_config())
    calls = 0

    def mark_step_begin() -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", mark_step_begin)

    module.on_train_batch_start({}, 0)
    module.on_validation_batch_start({}, 0)
    module.on_test_batch_start({}, 0)
    module.on_predict_batch_start({}, 0)

    assert calls == 4


@pytest.mark.parametrize(
    "compile_overrides",
    [
        {"enabled": False},
        {"mode": "default"},
        {"mode": "max-autotune-no-cudagraphs"},
    ],
)
def test_non_cuda_graph_compile_does_not_mark_batch(
    compile_overrides: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    compile_config = cast(
        "dict[str, object]",
        cast("dict[str, object]", config["training"])["compile"],
    )
    compile_config.update(compile_overrides)
    module = _TinyModule(config)
    calls = 0

    def mark_step_begin() -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", mark_step_begin)

    module.on_train_batch_start({}, 0)

    assert calls == 0


# ---------------------------------------------------------------------------
# _concat_padded
# ---------------------------------------------------------------------------


def test_concat_padded_single_chunk_passthrough() -> None:
    chunk = np.ones((2, 3))
    assert _concat_padded([chunk]) is chunk


def test_concat_padded_pads_time_axis() -> None:
    a = np.ones((2, 3, 4))  # T=3
    b = np.ones((1, 5, 4))  # T=5
    out = _concat_padded([a, b])
    assert out.shape == (3, 5, 4)  # batch concat, T padded to 5
    # padded region of `a` (time steps 3,4) is zero
    assert (out[0:2, 3:, :] == 0).all()
    # original content preserved
    assert (out[0:2, :3, :] == 1).all()


def test_concat_padded_low_dim_arrays_concatenated() -> None:
    a = np.array([1.0, 2.0])  # ndim 1
    b = np.array([3.0])
    out = _concat_padded([a, b])
    assert out.tolist() == [1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# _estimate_total_steps
# ---------------------------------------------------------------------------


def test_estimate_total_steps_from_steps_per_epoch_attr() -> None:
    m = _TinyModule(_config(max_epochs=4, steps_per_epoch=3))
    m.steps_per_epoch = 50

    class TaskBudgetTrainer:
        ckpt_path = None

        @property
        def estimated_stepping_batches(self):
            raise AssertionError("module-owned step budgets must not be compared")

    m._trainer = cast(Any, TaskBudgetTrainer())
    assert m._estimate_total_steps() == 200
    m.on_train_start()


def test_estimate_total_steps_from_config_steps_per_epoch() -> None:
    m = _TinyModule(_config(max_epochs=3, steps_per_epoch=10))
    assert m._estimate_total_steps() == 30


def test_estimate_total_steps_rejects_unresolved_count() -> None:
    m = _TinyModule(_config(steps_per_epoch=None))
    with pytest.raises(RuntimeError, match="step count is unresolved"):
        m._estimate_total_steps()


# ---------------------------------------------------------------------------
# configure_optimizers
# ---------------------------------------------------------------------------


class _OneStepTrainer:
    """What the trainer reports when a trial run limits it to a single batch."""

    estimated_stepping_batches = 1


@pytest.mark.parametrize("trial", ["dry_run", "fast_dev_run"])
def test_trial_run_takes_the_first_step_of_the_real_warmup(trial: str) -> None:
    config = _config(steps_per_epoch=None, warmup_steps=200)
    cast(dict[str, object], config["run"])[trial] = True
    module = _TinyModule(config)
    module._trainer = cast(Any, _OneStepTrainer())
    real = _TinyModule(_config(max_epochs=4, steps_per_epoch=100, warmup_steps=200))

    first_rates = [
        _configure_optimizer(m)["optimizer"].param_groups[0]["lr"] for m in (module, real)
    ]

    assert first_rates[0] == first_rates[1] == pytest.approx(0.01 * module.learning_rate)


def test_a_real_run_that_ends_inside_its_warmup_is_refused() -> None:
    module = _TinyModule(_config(steps_per_epoch=None, warmup_steps=200))
    module._trainer = cast(Any, _OneStepTrainer())
    with pytest.raises(RuntimeError, match="warmup_steps must be less than"):
        module.configure_optimizers()


def test_configure_optimizers_step_interval_no_warmup() -> None:
    m = _TinyModule(_config(max_epochs=2, steps_per_epoch=5))
    cfg = _configure_optimizer(m)
    assert isinstance(cfg["optimizer"], AdamW)
    assert cfg["lr_scheduler"]["interval"] == "step"
    assert isinstance(cfg["lr_scheduler"]["scheduler"], CosineAnnealingLR)


def test_configure_optimizers_epoch_warmup_uses_sequential() -> None:
    m = _TinyModule(
        _config(
            max_epochs=10,
            steps_per_epoch=None,
            warmup_steps=None,
            warmup_epochs=3,
        )
    )
    cfg = _configure_optimizer(m)
    assert cfg["lr_scheduler"]["interval"] == "epoch"
    assert isinstance(cfg["lr_scheduler"]["scheduler"], SequentialLR)


def test_configure_optimizers_respects_lr_and_betas() -> None:
    m = _TinyModule(
        _config(
            learning_rate=5e-4,
            weight_decay=0.01,
            steps_per_epoch=1,
            betas=(0.8, 0.95),
        )
    )
    opt = _configure_optimizer(m)["optimizer"]
    group = opt.param_groups[0]
    assert group["lr"] == pytest.approx(5e-4)
    assert group["weight_decay"] == pytest.approx(0.01)
    assert group["betas"] == (0.8, 0.95)


def test_optimizer_betas_are_explicit() -> None:
    m = _TinyModule(_config())
    assert m.optimizer_betas == (0.9, 0.999)


# ---------------------------------------------------------------------------
# test_prediction_payload defaults / collection / saving
# ---------------------------------------------------------------------------


def test_default_payload_empty_and_collect_noop() -> None:
    m = _TinyModule(_config())
    assert m.test_prediction_payload(batch=None, result={}) == {}
    # collecting an empty payload must not create a buffer
    m.collect_test_predictions(batch=None, result={})
    assert not getattr(m, "_test_pred_arrays", None)


def test_save_test_predictions_rejects_headline_diagnostic_overlap(
    tmp_path: Path,
) -> None:
    m = _TinyModule(_config(artifact_root=tmp_path))

    with pytest.raises(ValueError, match="must be disjoint"):
        m.save_test_predictions(
            metrics={"position_error_m": 0.1},
            diagnostic_metrics={"position_error_m": 0.1},
        )


def test_save_test_predictions_rejects_invalid_queue_dir_before_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PredModule(_TinyModule):
        def test_prediction_payload(self, batch, result):
            return {"position": result["position"]}

    artifact_root = tmp_path / "artifacts"
    module = _PredModule(_config(artifact_root=artifact_root))
    module._reset_test_prediction_buffer()
    module.collect_test_predictions(None, {"position": torch.zeros(1, 2, 3)})
    monkeypatch.setenv("TENNIS_REPRO_DIR", "relative/repro")

    with pytest.raises(QueueReproDirError, match="absolute"):
        module.save_test_predictions(metrics={"mae": 0.1})

    assert not (artifact_root / "test_predictions").exists()


def test_save_test_predictions_none_when_empty(tmp_path: Path) -> None:
    m = _TinyModule(_config(artifact_root=tmp_path))
    assert m.save_test_predictions() is None  # nothing collected


@pytest.mark.parametrize("explicit", [True, False])
def test_prediction_ids_preserve_namespace_and_legacy_paths(
    monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    from types import SimpleNamespace

    class Dataset:
        scenes = ["video_a/clip@cam@000000", "video_b/clip@cam@000000"]

        def __len__(self) -> int:
            return 2

    dataset = Dataset()
    if explicit:
        dataset.prediction_ids = dataset.scenes  # type: ignore[attr-defined]
    module = _TinyModule(_config())
    module._reset_test_prediction_buffer()
    monkeypatch.setattr(
        module,
        "_safe_trainer",
        lambda: SimpleNamespace(datamodule=SimpleNamespace(test_dataset=dataset)),
    )
    ids = module._scene_ids_for_test_batch(1) + module._scene_ids_for_test_batch(1)
    assert ids == (dataset.scenes if explicit else ["clip@cam@000000"] * 2)
    if explicit:
        with pytest.raises(ValueError, match="exceeds"):
            module._scene_ids_for_test_batch(1)


@pytest.mark.parametrize("ids", [None, "abc", ["same", "same"], [""], [3]])
def test_invalid_explicit_prediction_ids_fail(
    monkeypatch: pytest.MonkeyPatch, ids: object
) -> None:
    from types import SimpleNamespace

    class Dataset:
        prediction_ids = ids

        def __len__(self) -> int:
            return 2

    module = _TinyModule(_config())
    module._reset_test_prediction_buffer()
    monkeypatch.setattr(
        module,
        "_safe_trainer",
        lambda: SimpleNamespace(datamodule=SimpleNamespace(test_dataset=Dataset())),
    )
    with pytest.raises(ValueError, match="prediction_ids"):
        module._scene_ids_for_test_batch(1)
