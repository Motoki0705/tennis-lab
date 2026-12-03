"""Check how the CPU replay removes only the substitute CLIP forwards."""

from __future__ import annotations

import pytest
from association import summarize_spans


def event(stage, model, start, end, thread, process):
    return {
        "stage": stage,
        "start_ns": round(start * 1e9),
        "end_ns": round(end * 1e9),
        "thread_cpu_ns": round(thread * 1e9),
        "process_cpu_ns": round(process * 1e9),
        "attributes": {
            "model": model,
            "batch_shape": [3, 3, 256, 128],
            "batch_items": 3,
        },
    }


def test_only_clip_forwards_are_subtracted_from_each_matching_clock():
    events = [
        event("inference", "CLIP-ReID", 8, 10, 1.7, 3.2),
        event("decode", "CLIP-ReID", 1, 3, 1.3, 2.1),
        event("inference", "another_model", 3, 5, 1.1, 2.5),
        event("inference", "CLIP-ReID", 5, 6, 0.6, 1.4),
    ]
    result = summarize_spans(
        events, {"wall_s": 11, "thread_cpu_s": 6, "process_cpu_s": 12}
    )
    assert result["inference_crops"] == 6
    assert result["host_without_forward"] == pytest.approx(
        {"wall_s": 8, "thread_cpu_s": 3.7, "process_cpu_s": 7.4}
    )
    assert result["inclusive_spans"]["decode/CLIP-ReID"]["wall_s"] == 2


def test_overlapping_clip_forwards_are_rejected_before_subtraction():
    events = [
        event("inference", "CLIP-ReID", 1, 3, 1.5, 3.3),
        event("inference", "CLIP-ReID", 2, 4, 1.3, 2.8),
    ]
    with pytest.raises(ValueError, match="Overlapping CLIP forwards"):
        summarize_spans(events, {"wall_s": 11, "thread_cpu_s": 6, "process_cpu_s": 12})
