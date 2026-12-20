"""Tests for compact cross-domain synthetic dataset runtime contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.synthetic_data_generation.dataset.runtime import (
    PERFORMANCE_SCHEMA,
    ChunkWriter,
    DatasetPerformanceBudget,
    DatasetPerformanceMetrics,
    ForegroundDeltaBatch,
    SharedBackgroundStore,
    load_performance_metrics,
    write_performance_metrics,
)
from tests.support.synthetic_data_generation.dataset.runtime_fixtures import _delta


def test_chunk_writer_rejects_lexical_order_when_profile_order_differs(
    tmp_path: Path,
) -> None:
    writer = ChunkWriter(
        tmp_path / "chunks",
        attempt_token="attempt-1",
        camera_ids=("camera-z", "camera-a"),
        width=3,
        height=2,
    )
    batch = ForegroundDeltaBatch(
        chunk_id="chunk-000000",
        deltas=(_delta(0, "camera-a", 0), _delta(0, "camera-z", 1)),
        metadata=({}, {}),
    )

    with pytest.raises(ValueError, match="configured-camera order"):
        writer.write(batch)


def test_performance_metrics_parse_strictly_and_enforce_budget() -> None:
    raw: dict[str, object] = {
        "schema": PERFORMANCE_SCHEMA,
        "domain": "plcs",
        "wall_seconds": 5.0,
        "cpu_seconds": 2.0,
        "peak_rss_bytes": 100,
        "execution_device": "cuda:0",
        "cuda_peak_bytes": 50,
        "nht_invocations": 1,
        "background_cache_misses": 6,
        "complete_array_scans": 24,
        "generated_bytes": 200,
        "published_bytes": 100,
        "dense_reference_bytes": 200,
        "frame_count": 4,
        "camera_count": 6,
        "sample_count": 24,
    }
    metrics = DatasetPerformanceMetrics.from_dict(raw)
    budget = DatasetPerformanceBudget(
        maximum_wall_seconds=10.0,
        maximum_published_bytes=100,
        maximum_published_fraction_of_dense_reference=0.5,
        maximum_nht_invocations=1,
        maximum_background_cache_misses=6,
        maximum_complete_array_scans_per_sample=1,
        maximum_batch_frames=32,
        execution_device="cuda:0",
        require_cuda=True,
    )
    metrics.validate_budget(budget)

    raw["domain"] = 7
    with pytest.raises((TypeError, ValueError), match="domain"):
        DatasetPerformanceMetrics.from_dict(raw)
    with pytest.raises(ValueError, match="maximum_wall_seconds"):
        metrics.validate_budget(
            DatasetPerformanceBudget(
                maximum_wall_seconds=4.0,
                maximum_published_bytes=100,
                maximum_published_fraction_of_dense_reference=0.5,
                maximum_nht_invocations=1,
                maximum_background_cache_misses=6,
                maximum_complete_array_scans_per_sample=1,
                maximum_batch_frames=32,
                execution_device="cuda:0",
                require_cuda=True,
            )
        )


def test_performance_evidence_round_trip_is_budget_gated(tmp_path: Path) -> None:
    metrics = DatasetPerformanceMetrics(
        domain="blcs",
        wall_seconds=5.0,
        cpu_seconds=2.0,
        peak_rss_bytes=100,
        execution_device="cuda:0",
        cuda_peak_bytes=50,
        nht_invocations=1,
        background_cache_misses=2,
        complete_array_scans=4,
        generated_bytes=200,
        published_bytes=100,
        dense_reference_bytes=500,
        frame_count=2,
        camera_count=2,
        sample_count=4,
    )
    budget = DatasetPerformanceBudget(
        maximum_wall_seconds=10.0,
        maximum_published_bytes=100,
        maximum_published_fraction_of_dense_reference=0.2,
        maximum_nht_invocations=1,
        maximum_background_cache_misses=2,
        maximum_complete_array_scans_per_sample=1,
        maximum_batch_frames=32,
        execution_device="cuda:0",
        require_cuda=True,
    )
    path = tmp_path / "diagnostics" / "performance.json"

    write_performance_metrics(path, metrics=metrics, budget=budget)

    assert load_performance_metrics(path, budget=budget) == metrics
    with pytest.raises(FileExistsError, match="already exists"):
        write_performance_metrics(path, metrics=metrics, budget=budget)


def test_background_manifest_rejects_escape_reference(tmp_path: Path) -> None:
    root = tmp_path / "background-store"
    root.mkdir()
    (tmp_path / "outside.npy").write_bytes(b"outside")
    (root / "backgrounds.json").write_text(
        json.dumps(
            {
                "schema": "shared_render_background_store_v1",
                "scene_id": "scene-1",
                "depth_coordinate_space": "metric_scene_metres",
                "records": [
                    {
                        "camera_id": "camera-0",
                        "width": 2,
                        "height": 2,
                        "rgb": "../outside.npy",
                        "alpha": "../outside.npy",
                        "depth": "../outside.npy",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="contained relative path"):
        SharedBackgroundStore(root)
