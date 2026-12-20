from __future__ import annotations

import numpy as np
import pytest

from src.tasks.slcs.configuration import SLCSDataRuntimeConfig
from src.tasks.slcs.evaluation.ball_baseline import (
    TrainBallMean,
    _label_windows,
)
from tests.support.tasks.slcs.evaluation_cases.ball_baseline_fixtures import (
    runtime as runtime,
)
from tests.unit.tasks.slcs.conftest import data_config as data_config
from tests.unit.tasks.slcs.conftest import dino_spec as dino_spec
from tests.unit.tasks.slcs.conftest import synthetic_dataset as synthetic_dataset
from tests.unit.tasks.slcs.conftest import synthetic_split_file as synthetic_split_file


def test_fit_reads_only_train_without_dino_and_retains_quality(
    runtime: SLCSDataRuntimeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.slcs.evaluation import ball_baseline

    def no_dino(*args: object, **kwargs: object) -> None:
        pytest.fail("Label-only fitting must not read DINO caches")

    monkeypatch.setattr("src.tasks.slcs.data.dataset.load_dino_tokens", no_dino)
    calls = []

    def labels(config: SLCSDataRuntimeConfig, split: str) -> dict[str, np.ndarray]:
        calls.append(split)
        assert config.pipeline.quality == runtime.pipeline.quality
        assert split == "train", "Fitting must never inspect val/test labels"
        result: dict[str, np.ndarray] = _label_windows(config, split)
        return result

    monkeypatch.setattr(ball_baseline, "_label_windows", labels)
    baseline = TrainBallMean.fit(runtime)
    assert calls == ["train"]
    assert baseline.fit_report["positive_weight_count"] > 0
    assert baseline.runtime.pipeline.require_dino
    assert baseline.fit_report["label_view_overrides"] == {
        "require_dino": False,
        "augment": False,
    }


def test_changed_validation_labels_never_change_train_constant(
    runtime: SLCSDataRuntimeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.slcs.evaluation import ball_baseline

    before = TrainBallMean.fit(runtime)
    original_loader = ball_baseline._label_windows

    def changed(config: SLCSDataRuntimeConfig, split: str) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = original_loader(config, split)
        if split == "val":
            result["target_ball_position"] += 100
        return result

    monkeypatch.setattr(ball_baseline, "_label_windows", changed)
    after = TrainBallMean.fit(runtime)
    assert (
        before.fit_report["constant_normalized"]
        == after.fit_report["constant_normalized"]
    )
    expected = after.expected_labels("val")
    arrays = {key: value.copy() for key, value in expected.items()}
    arrays["pred_ball_position"] = arrays["target_ball_position"].copy()
    result = after.compare(
        arrays,
        expected=expected,
        split="val",
        domains=dict.fromkeys(arrays["video_ids"].tolist(), "held-out"),
        headline_error_m=0,
    )
    assert not result["in_sample"]
    assert result["rows"][0]["train_mean_error_m"] > 100
