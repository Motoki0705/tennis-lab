from __future__ import annotations

from src.synthetic_data_generation.dataset.runtime import (
    DatasetPerformanceBudget,
)


def _budget(
    *,
    maximum_nht_invocations: int = 8,
    maximum_batch_frames: int = 600,
    maximum_complete_array_scans_per_sample: int = 2,
) -> DatasetPerformanceBudget:
    return DatasetPerformanceBudget(
        maximum_wall_seconds=1800.0,
        maximum_published_bytes=35 * 1024**3,
        maximum_published_fraction_of_dense_reference=1.0,
        maximum_nht_invocations=maximum_nht_invocations,
        maximum_background_cache_misses=1,
        maximum_complete_array_scans_per_sample=(
            maximum_complete_array_scans_per_sample
        ),
        maximum_batch_frames=maximum_batch_frames,
        execution_device="cuda:0",
        require_cuda=True,
    )
