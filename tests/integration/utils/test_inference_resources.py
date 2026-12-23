import ctypes
import os
import select
import signal
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils import inference_resources as resources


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
        deadline = time.monotonic() + 120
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
            assert parent.wait(timeout=120) == -signal.SIGKILL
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
