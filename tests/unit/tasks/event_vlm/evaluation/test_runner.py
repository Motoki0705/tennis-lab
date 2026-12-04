import subprocess

import pytest

from src.tasks.event_vlm.evaluation.runner import GpuMemory


def test_memory_observation_recovers_from_a_transient_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def sample(
        command: list[str], *, timeout: int, **_: bool
    ) -> subprocess.CompletedProcess[str]:
        calls.append(timeout)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 0, stdout="80481\n")

    monkeypatch.setattr(subprocess, "run", sample)
    memory = GpuMemory()
    memory._sample_with_retry()
    assert calls == [5, 15]
    assert memory.sample_timeouts == 1
    assert memory.observed_peak() == (80481, None)


def test_repeated_memory_timeout_leaves_an_explicit_missing_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def sample(
        command: list[str], *, timeout: int, **_: bool
    ) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(subprocess, "run", sample)
    with GpuMemory() as memory:
        peak, reason = memory.observed_peak()
        assert peak is None
        assert reason is not None and "timed out after 15 seconds" in reason
        assert memory.sample_timeouts == 2
