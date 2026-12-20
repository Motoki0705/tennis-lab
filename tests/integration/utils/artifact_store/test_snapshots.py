from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.artifact_snapshots import FilesystemStore
from tests.support.artifact_snapshots import store as store


def test_snapshot_restoration_preserves_training_budget_rng_and_samples(store: FilesystemStore, tmp_path: Path) -> None:
    import torch

    from src.tasks.ball_detection.training.runtime.execution import CoordinateRuntime
    from src.tasks.ball_detection.training.temporal.runner import (
        train_temporal_model,
    )
    from tests.support.tasks.ball_detection.temporal import (
        prepare_fixture,
        small_model,
        update_budget,
    )

    prepared = prepare_fixture(tmp_path / "inputs")
    options = dict(architecture="dpt", phase="pretrain", manifest=prepared / "train_T32.json",
                   evaluation_manifest=prepared / "evaluation_T32.json", model_config=small_model("dpt"),
                   budget=update_budget(), runtime=CoordinateRuntime(cpu_threads=1), device=torch.device("cpu"),
                   augmentation=None, distance_px=20.)
    baseline = tmp_path / "baseline"
    train_temporal_model(output=baseline, **options)
    root = tmp_path / "interrupted"
    store.local_root = root
    receipts: list[dict[str, Any]] = []

    def persist(output: Path, stage: str) -> None:
        assert output == root
        receipts.append(store.publish(f"{stage}-{len(receipts)}"))

    train_temporal_model(output=root, stop_after_update=1, persist=persist, **options)
    root.rename(tmp_path / "discarded-vm")
    saved = receipts[-1]
    store.restore(saved["generation"], manifest_sha256=saved["manifest_sha256"])
    result = train_temporal_model(output=root, resume=root / "checkpoint-update-00000001.pt", persist=persist, **options)
    assert result["complete"] and result["updates_completed"] == result["sample_position"] == 3
    before = [json.loads(line) for line in (baseline / "train.jsonl").read_text().splitlines()]
    after = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    assert [r["pack_ids"] for r in before] == [r["pack_ids"] for r in after]
    assert [r["loss"] for r in before] == pytest.approx([r["loss"] for r in after], abs=1e-8)
    assert [r["update"] for r in after] == [1, 2, 3]
