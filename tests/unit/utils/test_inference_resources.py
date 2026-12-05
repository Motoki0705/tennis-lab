"""Sampling values and thread roles with fixed CPU, RAM and GPU readings."""

import ctypes
import errno
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections import namedtuple
from contextlib import closing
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


def test_sampling_process_reads_caller_and_updates_roles_and_temporary_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    native_id = threading.get_native_id()
    with closing(resources.ResourceSamplingProcess(time.perf_counter_ns(), .01, {native_id: "main"}, {})) as sampler:
        pid = sampler._process.pid
        state = os.fstat(sampler._output.fileno())
        assert state.st_size > 0
        (tmp_path / "temporary-array").write_bytes(b"x" * 97)
        sampler.update({native_id: "decode_prefetch"}, (tmp_path,))
        deadline = time.monotonic() + 5.
        while os.fstat(sampler._output.fileno()).st_size == state.st_size and time.monotonic() < deadline:
            time.sleep(.01)
        rows = []
        sampler.finish(lambda sample, temporary: rows.append((sample, temporary)))

    # The helper is a descendant for tree RSS, and thread rows describe the target PID.
    assert len(rows) >= 3
    assert rows[0][0]["process_cpu_percent"] is None
    assert rows[-1][0]["process_cpu_percent"] is not None
    assert rows[0][1] == 0
    assert rows[-1][1] == 97
    assert any(t["native_id"] == native_id and t["role"] == "main" for t in rows[0][0]["threads"])
    assert any(t["native_id"] == native_id and t["role"] == "decode_prefetch" for t in rows[-1][0]["threads"])
    assert all(t["native_id"] != pid for sample, _ in rows for t in sample["threads"])
    assert all(sample["process_tree_rss_bytes"] > sample["rss_bytes"] > 0 for sample, _ in rows)
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    assert sampler._output.closed


def test_killed_sampling_process_delivers_existing_samples_and_is_reaped() -> None:
    received = []
    with closing(resources.ResourceSamplingProcess(time.perf_counter_ns(), 60., {}, {})) as sampler:
        pid = sampler._process.pid
        os.kill(pid, signal.SIGKILL)
        with pytest.raises(RuntimeError, match=f"status {-signal.SIGKILL}"):
            sampler.finish(lambda sample, _: received.append(sample))
    assert len(received) == 1 and received[0]["rss_bytes"] > 0
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    assert sampler._output.closed


def test_sampling_process_close_reaps_running_child_on_body_error() -> None:
    sampler = resources.ResourceSamplingProcess(time.perf_counter_ns(), 60., {}, {})
    with pytest.raises(ValueError, match="body failed"), closing(sampler):
        raise ValueError("body failed")
    with pytest.raises(ChildProcessError):
        os.waitpid(sampler._process.pid, os.WNOHANG)
    assert sampler._output.closed


def test_sampling_process_rejects_exit_zero_without_the_final_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entrypoint = tmp_path / "ends_early.py"
    entrypoint.write_text("""
import os
from multiprocessing.connection import Connection

def _sampler_entrypoint(descriptor, config):
    with Connection(descriptor) as control:
        os.write(descriptor, b"R")
        assert control.recv() is None
""")
    monkeypatch.setattr(resources, "__file__", str(entrypoint))
    with (
        closing(resources.ResourceSamplingProcess(time.perf_counter_ns(), 60., {}, {})) as sampler,
        pytest.raises(RuntimeError, match="exited without finishing"),
    ):
        sampler.finish(lambda *_: pytest.fail("The child emitted no samples"))
    assert sampler._process.returncode == 0


def test_sampling_process_startup_error_closes_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entrypoint = tmp_path / "unavailable.py"
    entrypoint.write_text("""
def _sampler_entrypoint(descriptor, config):
    print('{"error":"OSError: resource source unavailable"}', flush=True)
    raise SystemExit(1)
""")
    monkeypatch.setattr(resources, "__file__", str(entrypoint))
    spawned = []

    def start(*args, **kwargs):
        process = subprocess.Popen(*args, **kwargs)
        spawned.append((process, kwargs["stdout"]))
        return process

    monkeypatch.setattr(resources, "subprocess", SimpleNamespace(Popen=start))
    with pytest.raises(RuntimeError, match="OSError: resource source unavailable"):
        resources.ResourceSamplingProcess(time.perf_counter_ns(), 60., {}, {})
    [(process, output)] = spawned
    assert process.returncode == 1
    assert output.closed
    with pytest.raises(ChildProcessError):
        os.waitpid(process.pid, os.WNOHANG)


def test_parent_sigkill_terminates_stopped_sampler_without_leaving_temp_files(tmp_path: Path) -> None:
    program = """
import os
import signal
import threading
from src.utils.inference_recording import InferenceRecorder

def record():
    with InferenceRecorder(None) as recorder:
        pid = recorder._resource_sampling._process.pid
        os.kill(pid, signal.SIGSTOP)
        _, status = os.waitpid(pid, os.WUNTRACED)
        assert os.WIFSTOPPED(status)
        print(pid, flush=True)
        threading.Event().wait()

thread = threading.Thread(target=record)
thread.start()
thread.join()
"""
    environment = os.environ | {"TMPDIR": str(tmp_path)}
    with subprocess.Popen(
        [sys.executable, "-c", program], stdout=subprocess.PIPE, text=True, env=environment,
        cwd=Path(resources.__file__).resolve().parents[2], start_new_session=True,
    ) as parent:
        assert parent.stdout is not None
        descriptor = -1
        sampler_exited = False
        try:
            assert select.select([parent.stdout], [], [], 5.0)[0]
            sampler_pid = int(parent.stdout.readline())
            descriptor = ctypes.CDLL(None, use_errno=True).pidfd_open(sampler_pid, 0)
            assert descriptor >= 0, os.strerror(ctypes.get_errno())
            assert not list(tmp_path.iterdir())
            parent.kill()
            assert parent.wait(timeout=5.0) == -signal.SIGKILL
            sampler_exited = bool(select.select([descriptor], [], [], 3.0)[0])
            assert sampler_exited
            assert not list(tmp_path.iterdir())
        finally:
            try:
                if parent.poll() is None or (descriptor >= 0 and not sampler_exited):
                    os.killpg(parent.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
