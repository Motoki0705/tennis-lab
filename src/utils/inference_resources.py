"""Process, thread, CPU and NVML samples on the recorder's monotonic clock."""

from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import psutil  # type: ignore[import-untyped]


class _NvmlMemory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class NvmlSampler:
    """Resolve CUDA devices by UUID, including when CUDA_VISIBLE_DEVICES reorders them."""

    def __init__(self, cuda_uuids: Mapping[str, str]) -> None:
        self._nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self._call("nvmlInit_v2")
        self._handles: dict[str, ctypes.c_void_p] = {}
        try:
            for device, cuda_uuid in cuda_uuids.items():
                handle = ctypes.c_void_p()
                uuid = f"GPU-{cuda_uuid.removeprefix('GPU-')}".encode("ascii")
                self._call("nvmlDeviceGetHandleByUUID", uuid, ctypes.byref(handle))
                self._handles[device] = handle
        except BaseException:
            self.close()
            raise

    def _call(self, name: str, *args: Any) -> None:
        result = getattr(self._nvml, name)(*args)
        if result:
            error_string = self._nvml.nvmlErrorString
            error_string.restype = ctypes.c_char_p
            raise RuntimeError(f"NVML {name}: {error_string(result).decode()} ({result})")

    def sample(self) -> dict[str, dict[str, int]]:
        result = {}
        for device, handle in self._handles.items():
            memory, utilization = _NvmlMemory(), _NvmlUtilization()
            self._call("nvmlDeviceGetMemoryInfo", handle, ctypes.byref(memory))
            self._call("nvmlDeviceGetUtilizationRates", handle, ctypes.byref(utilization))
            result[device] = {
                "utilization_percent": utilization.gpu,
                "used_bytes": memory.used,
                "total_bytes": memory.total,
            }
        return result

    def close(self) -> None:
        self._call("nvmlShutdown")


def _core_busy_percent(previous: Any, current: Any) -> float | None:
    # Linux guest time is already included in user/nice.
    times = {name: max(0., getattr(current, name) - getattr(previous, name))
             for name in current._fields if name not in {"guest", "guest_nice"}}
    total = sum(times.values())
    busy = sum(value for name, value in times.items() if name not in {"idle", "iowait"})
    return None if not total else 100. * busy / total


def _process_cpu_clock(pid: int) -> int:
    # Retain the precision of process_time_ns when observing another process.
    clock = ctypes.c_int()
    error = ctypes.CDLL(None).clock_getcpuclockid(pid, ctypes.byref(clock))
    if error:
        raise OSError(error, f"Cannot read CPU clock for PID {pid}: {os.strerror(error)}")
    return clock.value


class ResourceSampler:
    def __init__(self, started_ns: int, nvml: NvmlSampler | None, *, target_pid: int) -> None:
        self._started_ns = started_ns
        self._nvml = nvml
        self._process = psutil.Process(target_pid)
        self._process_clock = _process_cpu_clock(self._process.pid)
        self._previous_ns: int | None = None
        self._previous_process_ns = 0
        self._previous_threads: dict[int, float] = {}
        self._previous_cores: Sequence[Any] = ()

    def sample(self, roles: Mapping[int, str]) -> dict[str, Any]:
        now_ns = time.perf_counter_ns()
        process_ns = time.clock_gettime_ns(self._process_clock)
        thread_times = {thread.id: thread.user_time + thread.system_time for thread in self._process.threads()}
        cores = psutil.cpu_times(percpu=True)
        memory = psutil.virtual_memory()
        elapsed = None if self._previous_ns is None else (now_ns - self._previous_ns) / 1e9
        process_percent = None
        if elapsed:
            process_percent = 100. * (process_ns - self._previous_process_ns) / 1e9 / elapsed
        threads = []
        for tid, seconds in thread_times.items():
            previous = self._previous_threads.get(tid)
            percent = None if not elapsed or previous is None else 100. * max(0., seconds - previous) / elapsed
            threads.append({"native_id": tid, "role": roles.get(tid, "native"), "cpu_percent": percent})
        core_percent = [
            _core_busy_percent(self._previous_cores[index], core) if index < len(self._previous_cores) else None
            for index, core in enumerate(cores)
        ]
        rss_bytes = self._process.memory_info().rss
        children_rss = 0
        for child in self._process.children(recursive=True):
            try:
                children_rss += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        result = {
            "at_ns": now_ns - self._started_ns,
            "rss_bytes": rss_bytes,
            "process_tree_rss_bytes": rss_bytes + children_rss,
            "system_memory_available_bytes": memory.available,
            "system_memory_total_bytes": memory.total,
            "process_cpu_percent": process_percent,
            "threads": threads,
            "system_core_cpu_percent": core_percent,
            "gpu": {} if self._nvml is None else self._nvml.sample(),
        }
        self._previous_ns = now_ns
        self._previous_process_ns = process_ns
        self._previous_threads = thread_times
        self._previous_cores = cores
        result["sample_duration_ns"] = time.perf_counter_ns() - now_ns
        return result


def temporary_bytes(roots: Sequence[Path]) -> int:
    def check_scan_error(error: OSError) -> None:
        if not isinstance(error, FileNotFoundError):
            raise error

    total = 0
    for root in roots:
        if not root.is_dir():
            continue
        # Atomic publication can move a directory before the walker opens it.
        for directory, _, filenames in os.walk(root, onerror=check_scan_error):
            parent = Path(directory)
            for filename in filenames:
                path = parent / filename
                try:
                    if path.is_file():
                        total += path.stat().st_size
                except FileNotFoundError:
                    continue
    return total


_SAMPLER_TIMEOUT = 30.0
_SAMPLER_REAP_TIMEOUT = 2.0
_SAMPLER_READY = b"R"
_SAMPLER_BOOTSTRAP = """\
import ctypes
import json
import os
import signal
import sys

source, descriptor, encoded_config = sys.argv[1:]
config = json.loads(encoded_config)
parent = config["pid"]
owner = config["owner_tid"]
PR_SET_PDEATHSIG = 1
prctl = ctypes.CDLL(None, use_errno=True).prctl
prctl.argtypes = (ctypes.c_int,) + (ctypes.c_ulong,) * 4
if prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0):
    error = ctypes.get_errno()
    print(json.dumps({"error": f"PR_SET_PDEATHSIG failed: {os.strerror(error)} ({error})"}), flush=True)
    sys.exit(1)
# Linux uses the thread that launched the child. Check parent and owner after arming.
if os.getppid() != parent or not os.path.isdir(f"/proc/{parent}/task/{owner}"):
    sys.exit(1)

import runpy

runpy.run_path(source)["_sampler_entrypoint"](int(descriptor), config)
"""
_SampleReceiver = Callable[[dict[str, Any], int], None]
_SamplingState = tuple[dict[int, str], tuple[Path, ...]]


class ResourceSamplingProcess:
    """Sample the caller in a separate interpreter and transfer rows at shutdown."""

    def __init__(
        self,
        started_ns: int,
        interval: float,
        roles: Mapping[int, str],
        cuda_uuids: Mapping[str, str],
    ) -> None:
        config = json.dumps({
            "pid": os.getpid(), "owner_tid": threading.get_native_id(),
            "started_ns": started_ns, "interval": interval,
            "roles": dict(roles), "cuda_uuids": dict(cuda_uuids),
        }, allow_nan=False)
        self._control_error: str | None = None
        with ExitStack() as opening:
            self._output = opening.enter_context(tempfile.TemporaryFile("w+b"))
            local, peer = socket.socketpair()
            with local, peer:
                local.setblocking(False)
                self._control = opening.enter_context(Connection(local.detach()))
                # Resolve the source independently of the inference caller's working directory.
                self._process = subprocess.Popen(
                    [
                        sys.executable, "-I", "-c", _SAMPLER_BOOTSTRAP,
                        str(Path(__file__).resolve()), str(peer.fileno()), config,
                    ],
                    stdout=self._output, pass_fds=(peer.fileno(),),
                )
            opening.callback(self._reap)
            self._await_ready()
            self._cleanup = opening.pop_all()

    def _await_ready(self) -> None:
        if not self._control.poll(_SAMPLER_TIMEOUT):
            raise TimeoutError("Inference resource sampler did not start")
        ready = os.read(self._control.fileno(), 1)
        if not ready:
            self._process.wait(timeout=_SAMPLER_TIMEOUT)
            self._read_samples(None)
            raise RuntimeError(f"Inference resource sampler exited before startup (status {self._process.returncode})")
        if ready != _SAMPLER_READY:
            raise RuntimeError("Invalid startup message from the inference resource sampler")

    def update(self, roles: Mapping[int, str], roots: Sequence[Path]) -> None:
        """Update thread labels and temporary paths on the sampling process."""
        self._send((dict(roles), tuple(roots)))

    def _send(self, state: _SamplingState | None) -> None:
        if self._control_error is None:
            try:
                self._control.send(state)
            except OSError as error:
                self._control_error = f"{type(error).__name__}: {error}"
                if isinstance(error, BlockingIOError):
                    # A partial message can remain on the connection. Stop the child;
                    # the caller continues inference and reaps it at recorder exit.
                    try:
                        self._process.kill()
                    except OSError as kill_error:
                        self._control_error += f". Could not kill the sampler: {kill_error}"

    def finish(self, receive: _SampleReceiver) -> None:
        """Take the final sample and deliver all rows, preserving rows before an error."""
        try:
            self._send(None)
            try:
                self._process.wait(timeout=_SAMPLER_TIMEOUT)
            except subprocess.TimeoutExpired as error:
                raise TimeoutError(f"Inference resource sampler did not stop within {_SAMPLER_TIMEOUT:g} seconds") from error
            finished = self._read_samples(receive)
            if self._control_error is not None:
                raise RuntimeError(
                    f"Inference resource sampler control send failed (exit status {self._process.returncode}). "
                    f"{self._control_error}"
                )
            if self._process.returncode:
                raise RuntimeError(f"Inference resource sampler exited with status {self._process.returncode}")
            if not finished:
                raise RuntimeError("Inference resource sampler exited without finishing")
        finally:
            self.close()

    def _read_samples(self, receive: _SampleReceiver | None) -> bool:
        self._output.seek(0)
        for line in self._output:
            row = json.loads(line)
            if "error" in row:
                raise RuntimeError(f"Inference resource sampler: {row['error']}")
            if row.get("finished") is True:
                return True
            if receive is not None:
                receive(row["sample"], row["temporary_bytes"])
        return False

    def close(self) -> None:
        self._cleanup.close()

    def _reap(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
            try:
                self._process.wait(timeout=_SAMPLER_REAP_TIMEOUT)
            except subprocess.TimeoutExpired as error:
                raise TimeoutError(
                    f"Inference resource sampler could not be reaped within {_SAMPLER_REAP_TIMEOUT:g} seconds after SIGKILL"
                ) from error


def _run_sampler(control: Connection, config: dict[str, Any]) -> None:
    roles = {int(tid): role for tid, role in config["roles"].items()}
    roots: tuple[Path, ...] = ()
    nvml = NvmlSampler(config["cuda_uuids"]) if config["cuda_uuids"] else None
    try:
        sampler = ResourceSampler(config["started_ns"], nvml, target_pid=config["pid"])

        def save_sample() -> None:
            row = {"sample": sampler.sample(roles), "temporary_bytes": temporary_bytes(roots)}
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

        save_sample()
        os.write(control.fileno(), _SAMPLER_READY)
        deadline = time.monotonic() + config["interval"]
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                save_sample()
                deadline = time.monotonic() + config["interval"]
            elif control.poll(min(remaining, 1.0)):
                try:
                    state: _SamplingState | None = control.recv()
                except EOFError:
                    return
                if state is None:
                    save_sample()
                    break
                roles, roots = state
    finally:
        if nvml is not None:
            nvml.close()
    print('{"finished":true}', flush=True)


def _sampler_entrypoint(descriptor: int, config: dict[str, Any]) -> None:
    with Connection(descriptor) as connection:
        try:
            _run_sampler(connection, config)
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
            raise SystemExit(1) from None
