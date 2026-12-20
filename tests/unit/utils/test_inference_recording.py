"""Recorder contracts without models, video files or a GPU."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.inference_recording import (
    InferenceRecorder,
    model_action,
    model_event,
    span,
    wall_breakdown,
)


def test_wall_breakdown_partitions_nested_and_prefetched_work() -> None:
    # ns expressed as seconds for easy independent, hand-calculated expectations.
    events = [
        {"stage": "node", "start_ns": 0, "end_ns": 10_000_000_000, "depth": 0},
        {"stage": "postprocess", "start_ns": 1_000_000_000, "end_ns": 9_000_000_000, "depth": 1},
        {"stage": "decode", "start_ns": 2_000_000_000, "end_ns": 6_000_000_000, "depth": 2},
        {"stage": "inference", "start_ns": 4_000_000_000, "end_ns": 8_000_000_000, "depth": 2},
    ]
    assert wall_breakdown(events, 10_000_000_000) == {
        "unattributed": 2., "postprocess": 2., "decode": 2., "inference": 4.,
    }
    # A zero-length nested interval cannot consume its parent's remaining time.
    assert wall_breakdown([
        {"stage": "postprocess", "start_ns": 0, "end_ns": 10_000_000_000, "depth": 1},
        {"stage": "decode", "start_ns": 2_000_000_000, "end_ns": 2_000_000_000, "depth": 2},
    ], 10_000_000_000) == {"postprocess": 10., "unattributed": 0.}


def test_disabled_recording_never_reads_assets_or_creates_files(tmp_path: Path) -> None:
    class Model:
        @model_action("load", "fake", weights=lambda _: {"missing": tmp_path / "missing"}, device=lambda _: "cuda")
        def load(self) -> int:
            return 7

    assert Model().load() == 7
    with model_event("load", "fake", weights={"missing": tmp_path / "missing"}, device="cuda", dtype="float32", instance="1"), span("inference", batch_shape=[2, 3]):
        pass
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("interval", [0., -1., float("nan"), float("inf"), -float("inf")])
def test_invalid_sampling_interval_fails_before_resources_start(tmp_path: Path, interval: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        InferenceRecorder(tmp_path / "record.json", sample_interval=interval)
    assert not list(tmp_path.iterdir())
