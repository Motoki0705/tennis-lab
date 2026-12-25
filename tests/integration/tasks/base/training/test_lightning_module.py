from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.support.tasks.base.training.lightning_module_fixtures import (
    _config,
    _TinyModule,
    attach_trainer,
)


def test_save_test_predictions_uses_configured_run_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PredModule(_TinyModule):
        def test_prediction_payload(self, batch, result):
            return {"position": result["position"]}

    m = _PredModule(_config(artifact_root=tmp_path))
    monkeypatch.delenv("TENNIS_REPRO_DIR", raising=False)
    _trainer = attach_trainer(m)
    m._reset_test_prediction_buffer()

    # two batches of differing time length to exercise padding
    m.collect_test_predictions(None, {"position": torch.zeros(2, 3, 3)})
    m.collect_test_predictions(None, {"position": torch.ones(1, 5, 3)})

    npz_path = m.save_test_predictions(
        metrics={"position_error_m": 0.1},
        diagnostic_metrics={"x_error_m": 0.05, "loss_position": 0.01},
    )
    assert npz_path is not None
    assert (
        npz_path
        == tmp_path / "outputs/tiny/train/default/run-1/predictions/pred_test.npz"
    )
    loaded = np.load(npz_path)
    assert loaded["position"].shape == (3, 5, 3)  # batch 2+1, T padded to 5
    assert loaded["scene_ids"].shape == (3,)
    metrics = json.loads((npz_path.parent / "metrics.json").read_text())
    diagnostics = json.loads((npz_path.parent / "diagnostic_metrics.json").read_text())
    assert metrics == {"position_error_m": 0.1}
    assert diagnostics == {"x_error_m": 0.05, "loss_position": 0.01}


def test_save_test_predictions_isolated_between_queue_repro_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PredModule(_TinyModule):
        def test_prediction_payload(self, batch, result):
            return {"position": result["position"]}

    artifact_root = tmp_path / "artifacts"
    module = _PredModule(_config(artifact_root=artifact_root))
    _trainer = attach_trainer(module)
    repro_dirs = (tmp_path / "queue-a", tmp_path / "queue-b")

    saved_paths: list[Path] = []
    for index, repro_dir in enumerate(repro_dirs):
        monkeypatch.setenv("TENNIS_REPRO_DIR", str(repro_dir))
        module._reset_test_prediction_buffer()
        module.collect_test_predictions(
            None,
            {"position": torch.full((1, 2, 3), float(index))},
        )
        saved = module.save_test_predictions(metrics={"run": index})
        assert saved is not None
        saved_paths.append(saved)

    assert saved_paths == [
        repro_dirs[0] / "predictions" / "pred_test.npz",
        repro_dirs[1] / "predictions" / "pred_test.npz",
    ]
    for index, path in enumerate(saved_paths):
        assert np.load(path)["position"].item(0) == float(index)
        assert (path.parent / "metrics.json").is_file()
    assert not (artifact_root / "test_predictions").exists()


def test_saved_padding_excludes_short_batch_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PredModule(_TinyModule):
        def test_prediction_payload(
            self, batch: Any, result: dict[str, Any]
        ) -> dict[str, np.ndarray]:
            return {key: self._to_numpy(value) for key, value in result.items()}

    monkeypatch.delenv("TENNIS_REPRO_DIR", raising=False)
    module = PredModule(_config(artifact_root=tmp_path))
    _trainer = attach_trainer(module)
    for length in (2, 4):
        module.collect_test_predictions(
            None,
            {
                "position": torch.ones(1, length, 3),
                "padding_mask": torch.zeros(1, length, dtype=torch.bool),
            },
        )
    saved = module.save_test_predictions()
    assert saved is not None
    with np.load(saved) as payload:
        assert payload["padding_mask"].tolist() == [
            [False, False, True, True],
            [False, False, False, False],
        ]
        assert (~payload["padding_mask"]).sum() == 6
