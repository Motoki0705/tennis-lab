"""Sample device-wide NVML usage during a short CUDA qualification stage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread

from src.utils.inference_benchmark import _CudaMeasurements

SAMPLE_INTERVAL_S = 0.25


@contextmanager
def sampled_device_peak(
    cuda: _CudaMeasurements, report: dict[str, object]
) -> Iterator[None]:
    baseline = cuda.memory_used_bytes()
    samples = [baseline]
    errors = []
    stop = Event()

    def sample() -> None:
        try:
            samples.append(cuda.memory_used_bytes())
        except (OSError, RuntimeError) as error:
            errors.append(str(error))

    def collect() -> None:
        while not stop.wait(SAMPLE_INTERVAL_S):
            sample()

    worker = Thread(target=collect, name="nvml-memory-sampler", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        sample()
        peak = max(samples)
        allocated, reserved = cuda.torch_peak_bytes()
        report.update(
            nvml_scope="device-wide",
            nvml_sample_interval_seconds=SAMPLE_INTERVAL_S,
            nvml_samples=len(samples),
            nvml_before_bytes=baseline,
            nvml_sampled_peak_bytes=peak,
            nvml_sampled_peak_delta_bytes=peak - baseline,
            nvml_sampling_errors=sorted(set(errors)),
            torch_peak_allocated_bytes=allocated,
            torch_peak_reserved_bytes=reserved,
        )
