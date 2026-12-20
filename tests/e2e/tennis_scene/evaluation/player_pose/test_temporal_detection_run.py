from contextlib import contextmanager

from src.utils import inference_benchmark as benchmark_harness
from src.utils.inference_benchmark import (
    Backend,
    Batch,
    BenchmarkAdapter,
)
from tests.support.tennis_scene.temporal_detection import _Clock, _series
from tests.support.tennis_scene.temporal_detection import run as run


def test_paired_control_and_temporal_share_the_exact_prefix_and_timed_input_count(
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
    clock = _Clock()
    seen: list[int] = []
    measured = run.temporal_speed.measure_window

    @contextmanager
    def open_runtime(*args, **kwargs):
        yield clock

    def infer(images, stages):
        assert len(images) == 1 and clock.pending == 0
        value = images[0]
        seen.append(value)
        stages.measure_forward(Backend.PT16, clock.forward)
        clock.pending = 7 if value % 130 < 30 else 2

    monkeypatch.setattr(benchmark_harness, "perf_counter_ns", lambda: clock.ns)
    monkeypatch.setattr(run.temporal_speed, "_cuda_measurements", open_runtime)
    monkeypatch.setattr(
        run.temporal_speed,
        "measure_window",
        lambda *args, **kwargs: measured(*args, **kwargs, clock=lambda: clock.ns),
    )
    ids = run.speed.expected_ids(manifest["blocks"])
    monkeypatch.setattr(
        run.temporal_speed,
        "_short_batches",
        lambda *args: [Batch(key, (index,)) for index, key in enumerate(ids)],
    )
    result = run.temporal_speed.measure_control(
        BenchmarkAdapter(Backend.PT16, lambda: infer, {}),
        series,
        manifest,
        "a" * 64,
        "model/pt16",
        {},
    )
    assert seen == list(range(390))
    assert [
        row["first_output_ms_from_first_step"] for row in result["short"]["windows"]
    ] == [10] * 3
    steady = result["short"]["steady"]["summary"]["stage_wall"]
    assert steady.samples == 300 and steady.p50_ms == 5
    assert "long" not in result
