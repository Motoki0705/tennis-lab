import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-temporal-detr-detection"
)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return SimpleNamespace(
        **{
            name: importlib.import_module(name)
            for name in (
                "media_plan",
                "protocol",
                "run_sequence",
                "sequence_contract",
                "sequence_outputs",
                "smoke_pt16",
                "speed",
                "temporal_conditions",
                "temporal_speed",
                "verify_temporal_onnx",
            )
        }
    )


def _series(run, clip, camera, frame_count, frames):
    return run.media_plan.MediaSeries(
        f"video_000/clip_{clip}",
        camera,
        Path(f"{camera}.mp4"),
        {"path": f"{camera}.mp4", "sha256": "b" * 64},
        frame_count,
        (4, 2),
        frames,
    )


class _Event:
    def __init__(self, timer):
        self.timer = timer
        self.position = 0

    def record(self):
        self.position = self.timer.gpu_ms

    def elapsed_time(self, end):
        return end.position - self.position


class _Clock:
    def __init__(self):
        self.ns = self.gpu_ms = self.pending = 0
        self.events = (_Event(self), _Event(self))

    def synchronize(self):
        self.ns += (1 + self.pending) * 1_000_000
        self.gpu_ms += self.pending
        self.pending = 0

    def forward(self):
        self.ns += 1_000_000
        self.gpu_ms += 1

    def memory_used_bytes(self):
        return 500

    def torch_peak_bytes(self):
        return (100, 200)
