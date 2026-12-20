from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.utils.inference_benchmark_inputs import TimingSchedule


def _timing_report(
    schedule: TimingSchedule, input_sha: str, protocol_sha: str
) -> dict[str, Any]:
    return {
        "schema_version": 3,
        "case": {
            "name": "dino",
            "backend": "PT16",
            "batch_size": 1,
            "item_unit": "image",
            "input_manifest_sha256": input_sha,
            "settings": {
                "timing_protocol_sha256": protocol_sha,
                "timed_input_ids_sha256": schedule.timed_ids_sha256,
                "host_threads": 4,
                "opencv_threads": 1,
            },
        },
        "protocol": asdict(schedule.protocol),
        "environment": {
            "gpu": "NVIDIA GeForce RTX 5060 Ti",
            "fp32_precision": {"matmul": "ieee"},
        },
        "status": "ok",
        "parity_status": "not_evaluated",
        "parity_not_evaluated_reason": "PT32 excluded by scope",
        "samples": [
            {
                "block": 1 + i // 100,
                "ids": list(schedule.batch_ids[i % len(schedule.batch_ids)]),
                "items": 1,
            }
            for i in range(300)
        ],
        "summary": {
            "stage_wall": {
                "p50_ms_per_item": 12.0,
                "p95_ms_per_item": 20.0,
                "items_per_second": 75.0,
            },
            "model_gpu": {"p50_ms_per_item": 8.0, "p95_ms_per_item": 14.0},
        },
        "nvml_peak_minus_before_load_bytes": 2 * 1024**2,
        "torch_peak_allocated_bytes": 1024**2,
    }
