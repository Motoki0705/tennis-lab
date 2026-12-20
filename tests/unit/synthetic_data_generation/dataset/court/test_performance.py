"""Focused Court array-scan and measured-performance contracts."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from src.synthetic_data_generation.dataset.court.components.labels import (
    SEMANTIC_CLASS_NAMES,
)
from src.synthetic_data_generation.dataset.court.performance import (
    CourtPerformanceEvidence,
)
from src.synthetic_data_generation.dataset.court.schema import (
    COURT_PERFORMANCE_SCHEMA_V2,
    COURT_PERFORMANCE_SCHEMA_V3,
    COURT_SEMANTIC_CLASS_NAMES_V2,
    COURT_SEMANTIC_CLASS_NAMES_V3,
)
from src.synthetic_data_generation.dataset.runtime import (
    DatasetPerformanceMetrics,
)
from tests.support.synthetic_data_generation.dataset.court.performance_fixtures import (
    _budget,
)


def test_performance_evidence_round_trips_measured_court_budget() -> None:
    evidence = _post_render_rejection_evidence(fresh_rendered_sample_count=3)

    reopened = CourtPerformanceEvidence.from_dict(evidence.to_dict())

    assert reopened == evidence
    assert reopened.metrics.nht_invocations <= reopened.resolved_shard_count
    assert reopened.metrics.published_bytes == 900
    assert reopened.post_render_rejected_sample_count == 1
    assert reopened.accepted_staged_complete_array_scans == 2
    assert reopened.post_render_rejected_staged_complete_array_scans == 1
    assert reopened.budget.maximum_complete_array_scans_per_sample == 2


@pytest.mark.parametrize(
    ("schema", "class_names", "schema_value"),
    [
        (
            COURT_PERFORMANCE_SCHEMA_V2,
            COURT_SEMANTIC_CLASS_NAMES_V2,
            "court_dataset_performance_v3",
        ),
        (
            COURT_PERFORMANCE_SCHEMA_V3,
            COURT_SEMANTIC_CLASS_NAMES_V3,
            "court_dataset_performance_v4",
        ),
    ],
)
def test_singleton_performance_evidence_requires_exact_versioned_schema(
    schema: str,
    class_names: tuple[str, ...],
    schema_value: str,
) -> None:
    v1 = _post_render_rejection_evidence(fresh_rendered_sample_count=3)
    singleton = replace(
        v1,
        schema=schema,
        visible_points_by_class={name: 1 for name in class_names},
    )

    assert CourtPerformanceEvidence.from_dict(singleton.to_dict()) == singleton
    assert singleton.to_dict()["schema"] == schema_value

    mixed = copy.deepcopy(singleton.to_dict())
    semantic = mixed["semantic"]
    assert isinstance(semantic, dict)
    semantic["visible_points_by_class"] = {name: 1 for name in SEMANTIC_CLASS_NAMES}
    with pytest.raises(ValueError, match="semantic classes"):
        CourtPerformanceEvidence.from_dict(mixed)

    unknown = copy.deepcopy(singleton.to_dict())
    unknown["schema"] = "court_dataset_performance_v5"
    with pytest.raises(ValueError, match="Unknown Court performance schema"):
        CourtPerformanceEvidence.from_dict(unknown)


def test_array_scan_budget_is_equivalent_for_fresh_and_reused_shards() -> None:
    fresh = _post_render_rejection_evidence(fresh_rendered_sample_count=3)
    reused = _post_render_rejection_evidence(fresh_rendered_sample_count=0)

    assert fresh.metrics.complete_array_scans == 6
    assert reused.metrics.complete_array_scans == 3
    assert fresh.fresh_run_complete_array_scan_requirement == 6
    assert reused.fresh_run_complete_array_scan_requirement == 6
    assert fresh.complete_array_scan_budget_capacity == 6
    assert reused.complete_array_scan_budget_capacity == 6
    assert fresh.retained_nht_array_bytes == reused.retained_nht_array_bytes == 0

    for evidence in (fresh, reused):
        with pytest.raises(ValueError, match="cannot cover"):
            replace(
                evidence,
                budget=_budget(maximum_complete_array_scans_per_sample=1),
                complete_array_scan_budget_capacity=3,
            )


def test_performance_evidence_rejects_genuine_extra_staged_array_scan() -> None:
    evidence = _post_render_rejection_evidence(fresh_rendered_sample_count=3)
    excessive_metrics = replace(evidence.metrics, complete_array_scans=7)

    with pytest.raises(ValueError, match="Every accepted Court proposal"):
        replace(
            evidence,
            metrics=excessive_metrics,
            accepted_staged_complete_array_scans=3,
            staged_complete_array_scans=4,
        )


def test_performance_evidence_rejects_retained_nht_arrays() -> None:
    evidence = _post_render_rejection_evidence(fresh_rendered_sample_count=3)

    with pytest.raises(ValueError, match="cannot retain dense NHT arrays"):
        replace(evidence, retained_nht_array_bytes=1)


def _post_render_rejection_evidence(
    *,
    fresh_rendered_sample_count: int,
) -> CourtPerformanceEvidence:
    renderable_sample_count = 3
    reused_rendered_sample_count = renderable_sample_count - fresh_rendered_sample_count
    nht_invocations = int(fresh_rendered_sample_count > 0)
    metrics = DatasetPerformanceMetrics(
        domain="court",
        wall_seconds=12.0,
        cpu_seconds=4.0,
        peak_rss_bytes=1024,
        execution_device="cuda:0",
        cuda_peak_bytes=0,
        nht_invocations=nht_invocations,
        background_cache_misses=0,
        complete_array_scans=fresh_rendered_sample_count + renderable_sample_count,
        generated_bytes=1000,
        published_bytes=900,
        dense_reference_bytes=900,
        frame_count=2,
        camera_count=2,
        sample_count=2,
    )
    return CourtPerformanceEvidence(
        budget=_budget(),
        metrics=metrics,
        resolved_shard_count=8,
        maximum_shard_sample_count=3,
        request_path_count=nht_invocations,
        proposal_count=3,
        accepted_frame_count=2,
        rejected_frame_count=1,
        pre_render_checked_sample_count=3,
        pre_render_rejected_sample_count=0,
        renderable_sample_count=renderable_sample_count,
        post_render_rejected_sample_count=1,
        depth_conversion_count=2,
        fresh_rendered_sample_count=fresh_rendered_sample_count,
        reused_rendered_sample_count=reused_rendered_sample_count,
        nht_boundary_complete_array_scans=fresh_rendered_sample_count,
        accepted_staged_complete_array_scans=2,
        post_render_rejected_staged_complete_array_scans=1,
        staged_complete_array_scans=renderable_sample_count,
        fresh_run_complete_array_scan_requirement=6,
        complete_array_scan_budget_capacity=6,
        scene_validation_count=nht_invocations,
        preview_validation_count=2 * fresh_rendered_sample_count,
        loaded_array_bytes=300 if nht_invocations else 0,
        maximum_nht_live_array_bytes=100 if nht_invocations else 0,
        retained_nht_array_bytes=0,
        external_nht_boundary_wall_seconds=3.0 if nht_invocations else 0.0,
        shard_wall_seconds={"shard-000": 3.0} if nht_invocations else {},
        visible_points_by_class={name: 1 for name in SEMANTIC_CLASS_NAMES},
    )


def test_performance_evidence_counts_pre_render_rejection_without_array_scan() -> None:
    evidence = CourtPerformanceEvidence(
        budget=_budget(maximum_nht_invocations=1, maximum_batch_frames=1),
        metrics=DatasetPerformanceMetrics(
            domain="court",
            wall_seconds=1.0,
            cpu_seconds=0.5,
            peak_rss_bytes=1024,
            execution_device="cuda:0",
            cuda_peak_bytes=0,
            nht_invocations=1,
            background_cache_misses=0,
            complete_array_scans=2,
            generated_bytes=100,
            published_bytes=100,
            dense_reference_bytes=100,
            frame_count=1,
            camera_count=1,
            sample_count=1,
        ),
        resolved_shard_count=1,
        maximum_shard_sample_count=1,
        request_path_count=1,
        proposal_count=2,
        accepted_frame_count=1,
        rejected_frame_count=1,
        pre_render_checked_sample_count=2,
        pre_render_rejected_sample_count=1,
        renderable_sample_count=1,
        post_render_rejected_sample_count=0,
        depth_conversion_count=1,
        fresh_rendered_sample_count=1,
        reused_rendered_sample_count=0,
        nht_boundary_complete_array_scans=1,
        accepted_staged_complete_array_scans=1,
        post_render_rejected_staged_complete_array_scans=0,
        staged_complete_array_scans=1,
        fresh_run_complete_array_scan_requirement=2,
        complete_array_scan_budget_capacity=2,
        scene_validation_count=1,
        preview_validation_count=2,
        loaded_array_bytes=100,
        maximum_nht_live_array_bytes=100,
        retained_nht_array_bytes=0,
        external_nht_boundary_wall_seconds=0.25,
        shard_wall_seconds={"shard-000": 0.25},
        visible_points_by_class={name: 1 for name in SEMANTIC_CLASS_NAMES},
    )

    assert evidence.pre_render_rejected_sample_count == 1
    assert evidence.metrics.complete_array_scans == 2
