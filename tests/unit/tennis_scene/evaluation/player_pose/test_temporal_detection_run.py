import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.utils import inference_benchmark as benchmark_harness
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import (
    Backend,
    Batch,
    BenchmarkAdapter,
    BenchmarkCase,
)
from src.utils.video.types import FramePacket

RUN = (
    Path(__file__).resolve().parents[5]
    / "knowledge/runs/run-meiji-temporal-detr-detection"
)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return SimpleNamespace(
        **{
            name: importlib.import_module(name)
            for name in ("media_plan", "sequence_outputs", "speed")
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


def test_decoder_reads_display_order_and_nominal_stride_uses_published_grid(
    run, monkeypatch
):
    series = _series(run, "004", "cam1", 7, (0, 2, 3, 5, 6))
    counted = []

    def frames(path, *, max_frames):
        assert path == Path("cam1.mp4") and max_frames == 7
        for frame in range(7):
            counted.append(frame)
            yield FramePacket(frame, np.full((2, 4, 3), frame, dtype=np.uint8), (4, 2))

    monkeypatch.setattr(run.media_plan, "OpenCVVideoFrameReader", frames)
    assert list(series.inputs(1)) == list(range(7))
    assert list(series.inputs(2)) == [0, 2, 3, 5, 6]
    assert [
        (index, int(image[1, 3, 2]))
        for index, image in run.media_plan.decode_frames(series, series.inputs(2))
    ] == [(i, i) for i in (0, 2, 3, 5, 6)]
    assert counted == list(range(7))


def test_delayed_output_and_native_rows_keep_their_frame_and_reset_scope(run, tmp_path):
    ledgers = []
    resets = []
    for index, camera in enumerate(("cam1", "cam2")):
        series = _series(run, "004", camera, 3, (0, 2))
        ledger = run.sequence_outputs.SeriesLedger(
            series,
            1,
            lookahead_frames=1,
            reset=lambda camera_id=camera: resets.append(camera_id),
        )
        boxes = np.array(
            [[1, 0, 3, 2], [10 + index, 0, 20 + index, 2]], dtype=np.float32
        )
        raw = SimpleNamespace(
            boxes_xyxy=boxes,
            scores=np.array([0.5, 0.75]),
            query_kind=np.array([0, 1], dtype=np.uint8),
        )
        track = SimpleNamespace(
            boxes_xyxy=boxes[1:].copy(),
            scores=np.array([0.75]),
            track_ids=np.array([0], dtype=np.int64),
            origin=np.array([0], dtype=np.uint8),
            raw_index=np.array([1], dtype=np.int64),
        )
        ledger.consume(0)
        delayed = SimpleNamespace(
            source_frame=0, last_consumed_frame=1, raw=raw, tracks=track
        )
        with pytest.raises(ValueError, match="lookahead"):
            ledger.record(delayed)
        with pytest.raises(ValueError, match="fixed display order"):
            ledger.consume(2)
        ledger.consume(1)
        ledger.record(delayed)
        with pytest.raises(ValueError, match="duplication"):
            ledger.record(delayed)
        ledger.consume(2)
        ledger.record(
            SimpleNamespace(
                source_frame=1, last_consumed_frame=2, raw=raw, tracks=track
            )
        )
        boxes[1] = [90, 10, 95, 19]
        with pytest.raises(ValueError, match="explicit policy reason"):
            ledger.complete({})
        ledgers.append(ledger.complete({2: "official right boundary"}))

    expected = {item.series.key(frame) for item in ledgers for frame in (0, 2)}
    destination = tmp_path / "condition"
    run.sequence_outputs.write_condition(
        destination,
        ledgers,
        expected_frames=expected,
        model_id="model",
        backend="pt16",
        settings={"padding": "none"},
        provenance={"git_head": "f" * 40},
    )
    assert resets == ["cam1", "cam2"]
    receipt = json.loads((destination / "receipt.json").read_bytes())
    assert receipt["rows"]["sha256"] == dual_sha256(destination / "sequence-rows.jsonl")
    assert (
        len(receipt["series"]) == 2
        and receipt["series"][1]["observed_max_lookahead_source_frames"] == 1
    )
    events = [
        json.loads(line)
        for line in (destination / "sequence-rows.jsonl").read_text().splitlines()
    ]
    assert [
        (row["source_frame"], row["last_consumed_frame"], row["scoring_frame"])
        for row in events[:3]
    ] == [(0, 1, True), (1, 2, False), (2, None, True)]
    assert events[0]["raw"]["query_kind"] == [0, 1]
    assert events[0]["tracks"]["raw_index"] == [1]
    assert events[0]["tracks"]["origin"] == [0]
    assert events[0]["tracks"]["track_ids"] == events[3]["tracks"]["track_ids"] == [0]
    assert events[3]["raw"]["boxes_xyxy"][1] == [11, 0, 21, 2]
    for kind in ("raw", "tracks"):
        entry = receipt["outputs"][kind]
        path = destination / entry["path"]
        assert entry["sha256"] == dual_sha256(path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows[0]["model_id"] == (
            "model" if kind == "raw" else "model/native-track"
        )
        assert [(row["camera_id"], row["source_frame"]) for row in rows[1:]] == [
            ("cam1", 0),
            ("cam1", 2),
            ("cam2", 0),
            ("cam2", 2),
        ]
        assert (
            rows[1]["boxes_xyxy"][-1]
            == events[0][kind]["boxes_xyxy"][-1]
            == [10, 0, 20, 2]
        )
        assert rows[2]["boxes_xyxy"] == []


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


def test_speed_keeps_300_ordered_steady_samples_and_includes_terminal_sync(
    run, monkeypatch
):
    series = [
        _series(run, clip, camera, n, ())
        for clip, camera, n in (
            ("003", "cam0", 369),
            ("004", "cam3", 586),
            ("028", "cam1", 1288),
            ("028", "cam3", 1288),
        )
    ]
    manifest = run.speed.speed_manifest(series)
    assert [row["start"] for row in manifest["blocks"]] == [0, 200, 550]
    assert [row["stop_exclusive"] for row in manifest["blocks"]] == [130, 330, 680]
    assert manifest["long"]["stop_exclusive"] == 1288
    clock = _Clock()

    @contextmanager
    def open_runtime(*args, **kwargs):
        yield clock

    def infer(tail, stages):
        assert clock.pending == 0
        stages.measure_forward(Backend.PT16, clock.forward)
        clock.pending = tail

    monkeypatch.setattr(benchmark_harness, "_cuda_measurements", open_runtime)
    monkeypatch.setattr(benchmark_harness, "perf_counter_ns", lambda: clock.ns)
    ids = run.speed.expected_ids(manifest["blocks"])
    batches = [Batch(key, 99 if i % 130 < 30 else 9) for i, key in enumerate(ids)]
    report = benchmark_harness.benchmark(
        BenchmarkCase("test", Backend.PT16, 1, "image", "c" * 64),
        batches,
        {Backend.PT16: BenchmarkAdapter(Backend.PT16, lambda: infer, {})},
        protocol=run.speed.SHORT_PROTOCOL,
        parity_not_evaluated_reason="fixture",
    )
    steady = run.speed.summarize_steady(report.samples, manifest)
    assert clock.pending == 0 and len(report.samples) == 390
    assert steady["summary"]["stage_wall"].samples == 300
    assert (
        steady["summary"]["stage_wall"].p50_ms
        == steady["summary"]["stage_wall"].p95_ms
        == 12
    )
    assert steady["summary"]["model_gpu"].p50_ms == 1
    assert all(block["first_output_wall_ms"] == 102 for block in steady["blocks"])
    with pytest.raises(ValueError, match="frame count, block or order"):
        run.speed.summarize_steady(
            [report.samples[1], report.samples[0], *report.samples[2:]], manifest
        )
