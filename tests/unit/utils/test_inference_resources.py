"""Sampling values and thread roles with fixed CPU, RAM and GPU readings."""

import errno
import os
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.utils import inference_resources as resources

CpuTimes = namedtuple("CpuTimes", "user system idle iowait guest")


def test_temporary_bytes_keeps_scanning_after_atomic_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "components"
    staging = {root / ".writing-first", root / ".writing-second"}
    for directory in staging:
        directory.mkdir(parents=True)
        (directory / "array.npy").write_bytes(b"abc")

    scandir = os.scandir
    published = tmp_path / "published"

    def publish_before_open(directory: str | Path):
        path = Path(directory)
        if path in staging and not published.exists():
            path.rename(published)
        return scandir(directory)

    monkeypatch.setattr(os, "scandir", publish_before_open)
    assert resources.temporary_bytes((root,)) == 3
    assert (published / "array.npy").is_file()


def test_temporary_bytes_reports_scan_io_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "scandir", Mock(side_effect=OSError(errno.EIO, "scan failed")))
    with pytest.raises(OSError, match="scan failed"):
        resources.temporary_bytes((tmp_path,))


def test_resource_samples_report_delta_per_core_and_native_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([1_000_000_000, 1_003_000_000, 3_000_000_000, 3_003_000_000])
    cpu_clock = Mock(return_value=19)
    cpu_time = Mock(side_effect=[200_000_000, 1_700_000_000])
    monkeypatch.setattr(resources, "_process_cpu_clock", cpu_clock)
    monkeypatch.setattr(resources, "time", SimpleNamespace(
        perf_counter_ns=lambda: next(clock), clock_gettime_ns=cpu_time))
    threads = iter([
        [SimpleNamespace(id=11, user_time=.25, system_time=0.)],
        [SimpleNamespace(id=11, user_time=1.25, system_time=.25),
         SimpleNamespace(id=47, user_time=.25, system_time=0.)],
    ])
    sampler_process = SimpleNamespace(pid=50, memory_info=lambda: SimpleNamespace(rss=1024))
    child = SimpleNamespace(pid=71, memory_info=lambda: SimpleNamespace(rss=4096))
    exited_child = SimpleNamespace(pid=123, memory_info=Mock(side_effect=resources.psutil.NoSuchProcess(123)))
    children = Mock(return_value=[sampler_process, child, exited_child])
    sampled_process = Mock(return_value=SimpleNamespace(
        pid=11, threads=lambda: next(threads), memory_info=lambda: SimpleNamespace(rss=8192), children=children))
    monkeypatch.setattr(resources.psutil, "Process", sampled_process)
    cores = iter([
        [CpuTimes(1., 1., 2., 0., 0.), CpuTimes(1., 1., 2., 0., 0.)],
        [CpuTimes(2., 1., 2., 1., .5), CpuTimes(1., 2., 3., 0., 0.)],
    ])
    monkeypatch.setattr(resources.psutil, "cpu_times", lambda *, percpu: next(cores))
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=65536, total=131072))
    gpu = {"cuda:0": {"utilization_percent": 83, "used_bytes": 8192, "total_bytes": 16384}}
    sampler = resources.ResourceSampler(0, Mock(sample=lambda: gpu), target_pid=11)
    initial = sampler.sample({11: "main"})
    assert initial["at_ns"] == 10**9 and initial["system_core_cpu_percent"] == [None, None]
    assert initial["process_cpu_percent"] is None
    second = sampler.sample({11: "main", 47: "decode_prefetch"})
    assert second == {
        "at_ns": 3 * 10**9, "sample_duration_ns": 3_000_000, "process_cpu_percent": 75.,
        "system_core_cpu_percent": [50., 50.],
        "threads": [{"native_id": 11, "role": "main", "cpu_percent": 62.5},
                    {"native_id": 47, "role": "decode_prefetch", "cpu_percent": None}],
        "gpu": gpu, "rss_bytes": 8192, "process_tree_rss_bytes": 13312, "system_memory_available_bytes": 65536,
        "system_memory_total_bytes": 131072,
    }
    sampled_process.assert_called_once_with(11)
    cpu_clock.assert_called_once_with(11)
    assert [call.args for call in cpu_time.call_args_list] == [(19,), (19,)]
    children.assert_called_with(recursive=True)
