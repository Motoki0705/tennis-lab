"""Supervise one LSF job using the host Python, even if its venv is damaged."""

import copy
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

from probes import (
    DRIVE_CONFIG,
    DRIVE_ROOT,
    INPUT_DIRECTORY,
    LOG_NAMES,
    REMOTE_SCRIPTS,
    RUN_ID,
    Refused,
    find_run,
    gpu_sample,
    require_space,
)
from records import (
    OUTPUT_DIRECTORY,
    SOURCE_DIRECTORY,
    drive_uri,
    lease,
    rclone_args,
    read_json,
    require_private_root,
    scratch_home,
    transition,
    utc_now,
    write_json,
)

HEARTBEAT_SECONDS = 60
GPU_RECHECK_SECONDS = 60
GPU_SAMPLE_SECONDS = 1
DRIVE_FAILURE_SECONDS = 600
SYNC_SECONDS = 45
ENVIRONMENT_SECONDS = 600  # Reading the environment takes minutes while the share is busy.
CANCEL_SECONDS = 13  # #3087 measured SIGKILL about 18s after the first SIGINT.
CANCEL_LOG_BYTES = 128 * 1024
POLL_SECONDS = 0.2
DRIVE_SKILL = Path(".agents/skills/tennis-drive")


class JobFailure(Exception):
    def __init__(self, reason, exit_code=1, state="failed"):
        super().__init__(reason)
        self.reason = reason
        self.exit_code = exit_code
        self.state = state


class JobCancelled(Exception):
    pass


class CommandFailed(Exception):
    pass


class DeadlineReached(CommandFailed):
    pass


def _terminate(process, signum):
    # The workload and its own descendants have a private process group.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signum)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=1)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class Job:
    def __init__(self, root, run_id):
        self.root = root
        self.run = root / "runs" / run_id
        self.source = self.run / SOURCE_DIRECTORY
        self.record = self.run / "record"
        self.status_path = self.record / "status.json"
        self.scratch = None
        self.status: Any = None
        self.env = os.environ.copy()
        self.cancellation: Any = None
        self.lock = threading.Lock()
        self.stop_watch = threading.Event()
        self.wake_watch = threading.Event()
        self.watch_failure = None
        self.watch = None
        self.drive_failed_since = None
        self.drive_folder_id = None

    @property
    def uses_gpu(self):
        return self.status["resources"]["queue"] == "gpu"

    def cancel(self, signum, _frame):
        if self.cancellation is None:
            self.cancellation = (signum, time.monotonic() + CANCEL_SECONDS)

    def expire(self, _signum, _frame):
        """End the workload at LSF's run limit, which leaves 10 minutes to save the record."""
        if not self.stop_watch.is_set():
            self.watch_failure = JobFailure("time_limit", exit_code=128 + signal.SIGUSR2)

    def _check(self, watching=False, allow_cancelled=False):
        if self.cancellation is not None and not allow_cancelled:
            raise JobCancelled()
        if watching and self.stop_watch.is_set():
            raise JobCancelled()
        if not watching and self.watch_failure:
            raise self.watch_failure
        if not self.record.is_dir():
            raise JobFailure("run_storage_lost")

    def _command(self, args, *, deadline=None, output=None, errors=None, watching=False, allow_cancelled=False):
        self._check(watching, allow_cancelled)
        if deadline is not None and time.monotonic() >= deadline:
            raise DeadlineReached
        try:
            process = subprocess.Popen(
                args, env=self.env, cwd=str(self.source),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if output is None else output,
                stderr=subprocess.DEVNULL if errors is None else errors,
                start_new_session=True,
            )
        except OSError as exc:
            raise CommandFailed("command unavailable") from exc
        try:
            while True:
                self._check(watching, allow_cancelled)
                if allow_cancelled and self.cancellation is not None:
                    cancel_deadline = self.cancellation[1]
                    deadline = cancel_deadline if deadline is None else min(deadline, cancel_deadline)
                wait = POLL_SECONDS
                if deadline is not None:
                    wait = min(wait, deadline - time.monotonic())
                    if wait <= 0:
                        raise DeadlineReached
                try:
                    stdout, _ = process.communicate(timeout=wait)
                    return process.returncode, stdout
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            _terminate(process, self.cancellation[0] if self.cancellation else signal.SIGTERM)
            raise

    def _checked_command(self, args, **kwargs):
        code, stdout = self._command(args, **kwargs)
        if code:
            raise CommandFailed(f"command exited {code}")
        return stdout

    def _drive(self, *args, **kwargs):
        try:
            command = rclone_args(self.root, *args)
        except (OSError, ValueError) as exc:
            raise CommandFailed("Drive configuration unavailable") from exc
        return self._checked_command(command, **kwargs)

    def _log(self, message):
        with (self.record / "job.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{utc_now()} {message}\n")

    def _write(self):
        write_json(self.status_path, self.status)

    def _state(self, state, **fields):
        with self.lock:
            transition(self.status, state, utc_now(), **fields)
            self._write()
        self.wake_watch.set()

    def _snapshot(self, state=None, **fields):
        with self.lock:
            status = copy.deepcopy(self.status)
        stamp = utc_now()
        status["record_synced_at"] = stamp
        if state is not None:
            transition(status, state, stamp, **fields)
        return status

    def _publish(self, status, *, deadline, watching=False, terminal=False, small=False):
        """Commit the Drive status only after its record files have been uploaded."""
        remote = drive_uri(status["drive_record"])
        flags = []
        if self.drive_folder_id:
            remote = DRIVE_ROOT.split(":", 1)[0] + ":"
            flags = ["--drive-root-folder-id", self.drive_folder_id]
        status_uri = remote + ("" if remote.endswith(":") else "/") + "status.json"
        options = dict(deadline=deadline, watching=watching, allow_cancelled=small)
        with tempfile.TemporaryDirectory(dir=str(self.run), prefix=".publish-") as scratch:
            stage = Path(scratch)
            for name in LOG_NAMES:
                source = self.record / name
                if not source.is_file():
                    continue
                with source.open("rb") as handle:
                    remaining = os.fstat(handle.fileno()).st_size
                    if small and remaining > CANCEL_LOG_BYTES:
                        handle.seek(remaining - CANCEL_LOG_BYTES)
                        name = source.stem + ".tail" + source.suffix
                        remaining = CANCEL_LOG_BYTES
                    with (stage / name).open("wb") as target:
                        while remaining:
                            self._check(watching, small)
                            if time.monotonic() >= deadline:
                                raise CommandFailed("record snapshot timed out")
                            chunk = handle.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise CommandFailed("log changed during snapshot")
                            target.write(chunk)
                            remaining -= len(chunk)
            self._drive(*flags, "copy", "--checksum", "--no-traverse", str(stage), remote, **options)
            path = stage / "status.json"
            write_json(path, status)
            if terminal:
                # The last cancellation check gates publication. Once Drive
                # acknowledges this payload, the local status must be identical.
                self._check(allow_cancelled=small)
                options["allow_cancelled"] = True
            self._drive(*flags, "copyto", "--checksum", str(path), status_uri, **options)

    def _bind_drive_folder(self):
        # Resolve the Drive ID once so cancellation need not traverse the remote
        # directory hierarchy twice within LSF's signal deadline.
        parent, name = self.status["drive_record"].rsplit("/", 1)
        try:
            result = self._drive(
                "lsjson", "--dirs-only", "--no-modtime", "--no-mimetype", drive_uri(parent),
                deadline=time.monotonic() + 15,
            )
            matches = [entry for entry in json.loads(result.decode()) if entry["Name"] == name]
        except (CommandFailed, KeyError, TypeError, ValueError):
            matches = []
        if len(matches) > 1:
            raise JobFailure("drive_record_ambiguous")
        if matches and matches[0].get("ID"):
            self.drive_folder_id = matches[0]["ID"]
        else:
            self._warn("drive_record_folder_id_unavailable")

    def _query_gpu(self, *, watching=False, deadline=None):
        def query(args):
            limit = time.monotonic() + 8
            if deadline is not None:
                limit = min(limit, deadline)
            return self._checked_command(args, deadline=limit, watching=watching).decode("utf-8")

        return gpu_sample(query)

    def _record_gpu(self, sample):
        csv_path = self.record / "gpu.csv"
        with csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if handle.tell() == 0:
                writer.writerow(("at", "name", "memory_mib", "utilization_pct", "power_w", "compute_pids", "foreign_pids"))
            writer.writerow([
                utc_now(), sample["name"], sample["memory_mib"], sample["utilization_pct"],
                sample["power_w"], " ".join(map(str, sample["compute_pids"])),
                " ".join(map(str, sample["foreign_pids"])),
            ])
        with self.lock:
            gpu = self.status["gpu"]
            gpu["peak_memory_mib"] = max(gpu["peak_memory_mib"], sample["memory_mib"])
            if self.status["state"] == "running" and sample["foreign_pids"]:
                gpu["foreign_process_detections"] += 1
                self._warn("foreign_gpu_process")

    def _warn(self, warning):
        if warning not in self.status["warnings"]:
            self.status["warnings"].append(warning)

    def _pause(self, seconds, *, until=None):
        deadline = time.monotonic() + seconds
        if until is not None:
            deadline = min(deadline, until)
        while True:
            self._check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(POLL_SECONDS, remaining))

    def _gpu_preflight(self, deadline, stage):
        while deadline is None or time.monotonic() < deadline:
            samples = []
            try:
                for index in range(3):
                    if index:
                        self._pause(GPU_SAMPLE_SECONDS, until=deadline)
                    sample = self._query_gpu(deadline=deadline)
                    self._record_gpu(sample)
                    samples.append(sample)
            except (CommandFailed, ValueError) as exc:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                raise JobFailure("gpu_query_failed") from exc
            if deadline is not None and time.monotonic() >= deadline:
                break
            blocked_by = []
            if any(sample["foreign_pids"] for sample in samples):
                blocked_by.append("foreign_process")
            if any(sample["memory_mib"] > 2048 for sample in samples):
                blocked_by.append("memory")
            if all(sample["utilization_pct"] > 10 for sample in samples):
                blocked_by.append("utilization")
            with self.lock:
                self.status["gpu"]["preflight"] = {"stage": stage, "samples": samples, "blocked_by": blocked_by}
                self._write()
            if not blocked_by and (deadline is None or time.monotonic() < deadline):
                return
            if deadline is None:
                break
            self._pause(GPU_RECHECK_SECONDS, until=deadline)
        raise JobFailure("gpu_busy", exit_code=75, state="gpu_busy")

    def _drive_retry_delay(self, started):
        now = time.monotonic()
        if self.drive_failed_since is None:
            self.drive_failed_since = now
        cutoff = self.drive_failed_since + DRIVE_FAILURE_SECONDS
        if now >= cutoff:
            return None
        # The cutoff schedules a final attempt, which gets the usual I/O timeout.
        return max(0, min(started + HEARTBEAT_SECONDS, cutoff) - now)

    def _watch_record(self):
        delay: float = HEARTBEAT_SECONDS
        try:
            while not self.stop_watch.is_set():
                self.wake_watch.wait(delay)
                self.wake_watch.clear()
                self._check(watching=True)
                if self.status["state"] == "running" and self.uses_gpu:
                    try:
                        self._record_gpu(self._query_gpu(watching=True))
                    except (CommandFailed, ValueError):
                        with self.lock:
                            self._warn("gpu_sample_failed")
                with self.lock:
                    self.status["heartbeat_at"] = utc_now()
                    self._write()
                snapshot = self._snapshot()
                started = time.monotonic()
                try:
                    self._publish(snapshot, deadline=started + SYNC_SECONDS, watching=True)
                except CommandFailed:
                    delay = self._drive_retry_delay(started)
                    self._log("periodic Drive save failed")
                    if delay is None:
                        raise JobFailure("drive_save_failed") from None
                else:
                    self.drive_failed_since = None
                    with self.lock:
                        self.status["record_synced_at"] = snapshot["record_synced_at"]
                        self._write()
                    delay = max(0, started + HEARTBEAT_SECONDS - time.monotonic())
        except JobCancelled:
            return
        except JobFailure as exc:
            self.watch_failure = exc
        except OSError:
            self.watch_failure = JobFailure("run_storage_lost")

    def _check_environment(self, args, reason):
        """Return the output of a command that reads the environment. ``reason`` is what its failure means."""
        with (self.record / "job.log").open("ab") as log:
            try:
                return self._checked_command(args, deadline=time.monotonic() + ENVIRONMENT_SECONDS, errors=log)
            except DeadlineReached as exc:
                raise JobFailure("environment_timeout") from exc
            except CommandFailed as exc:
                raise JobFailure(reason) from exc

    def _load_environment(self):
        env_script = self.source / REMOTE_SCRIPTS / "env.sh"
        self.env["TENNIS_MEIJI_IA_ROOT"] = str(self.root)
        data = self._check_environment(
            ["bash", "-c", 'source "$1" --job >&2 || exit; env -0', "env", str(env_script)], "environment_invalid",
        )
        self.env = dict(
            os.fsdecode(entry).split("=", 1) for entry in data.split(b"\0") if entry
        )
        # A script invoked by absolute path, or from a Hydra working directory,
        # otherwise falls through to the shared venv's editable checkout.
        self.env.pop("PYTHONHOME", None)
        if not self.env.get("PYTHONPATH"):
            raise JobFailure("environment_invalid")
        self.env["PYTHONPATH"] = os.pathsep.join((str(self.source), self.env["PYTHONPATH"]))
        self.env["VIRTUAL_ENV"] = str(self.root / "venv")
        self.env["PYTHONUNBUFFERED"] = "1"
        self.env["RCLONE_CONFIG"] = str(Path.home() / DRIVE_CONFIG)

    def _stage_inputs(self):
        try:  # The disks may have filled up while the job was waiting in the queue.
            space = require_space(sum(item["total_bytes"] for item in self.status["inputs"]))
        except Refused as exc:
            self._log(str(exc))
            raise JobFailure(exc.reason) from exc
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise JobFailure("space_unknown") from exc
        if space == "df":
            with self.lock:
                self._warn("share_quota_unavailable")
        try:
            scratch = scratch_home() / self.run.name
            scratch.mkdir(mode=0o700)
            self.scratch = scratch
        except OSError as exc:
            raise JobFailure("scratch_unavailable") from exc
        # The system disk is not a place for data. The share is slow to delete it, so
        # control.py does that after the job has returned its slot.
        inputs = self.run / INPUT_DIRECTORY
        inputs.mkdir()
        drive_skill = self.source / DRIVE_SKILL
        python = str(self.root / "venv/bin/python")
        for item in self.status["inputs"]:
            drive_path = item["drive_path"]
            self._log(f"input download started: {drive_path}")
            started = time.monotonic()
            try:
                result = json.loads(self._checked_command([
                    python, str(drive_skill / "scripts/drive.py"),
                    "--remote-root", DRIVE_ROOT,
                    "download-tree", drive_path,
                    str(inputs / drive_path), "--manifest-pins", str(drive_skill / "references/manifest-pins.json"),
                ]).decode("utf-8"))
                if (result["source"] != drive_path or result["status"] != "completed"
                        or result["verified"] is not True or not isinstance(result["reused"], bool)
                        or result["total_files"] <= 0 or result["total_bytes"] < 0
                        or len(result["expected_manifest_sha256"]) != 64):
                    raise ValueError("unverified input receipt")
            except (CommandFailed, ValueError, KeyError, TypeError) as exc:
                raise JobFailure("inputs_missing") from exc
            elapsed = round(time.monotonic() - started, 3)
            with self.lock:
                item.update({key: result[key] for key in (
                    "status", "verified", "reused", "total_files", "total_bytes", "expected_manifest_sha256",
                )})
                item["elapsed_seconds"] = elapsed
                self._write()
            self._log(f"input download completed in {elapsed:.3f}s: {drive_path}")
        self.env["TMPDIR"] = str(scratch)
        self.env["TENNIS_MEIJI_IA_INPUT_DIR"] = str(inputs)
        self.env["TENNIS_MEIJI_IA_RUN_ID"] = self.run.name
        self.env["TENNIS_MEIJI_IA_OUTPUT_DIR"] = str(self.run / OUTPUT_DIRECTORY)
        destination = self.status["outputs"]["drive_path"]
        if destination:
            self.env["TENNIS_MEIJI_IA_DRIVE_OUTPUTS"] = drive_uri(destination)
            self.env["TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT"] = drive_uri(destination).split(":", 1)[1]
        else:
            self.env.pop("TENNIS_MEIJI_IA_DRIVE_OUTPUTS", None)
            self.env.pop("TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT", None)

    def _cuda_preflight(self):
        code = (
            "import pathlib, sys, torch, src; "
            "assert pathlib.Path(src.__file__).resolve().parent.parent == pathlib.Path(sys.argv[1]); "
            "assert torch.cuda.is_available() and torch.cuda.device_count() == 1; "
            "print(torch.cuda.get_device_name(0))"
        )
        name = self._check_environment(
            [str(self.root / "venv/bin/python"), "-c", code, str(self.source)], "cuda_unavailable",
        ).decode().strip()
        if not name:
            raise JobFailure("cuda_unavailable")
        with self.lock:
            self.status["gpu"]["device"] = name

    def _check_dependency(self):
        after = self.status["after"]
        if after and read_json(find_run(after) / "record/status.json")["state"] != "completed":
            raise JobFailure("dependency_failed", state="cancelled")

    def _save_outputs(self, destination):
        """Send the result files while the run still counts as running, however long it takes."""
        self._log("output upload started")
        cutoff = None
        while True:
            try:
                self._drive("copy", "--checksum", "--no-traverse", "--low-level-retries", "10",
                            str(self.run / OUTPUT_DIRECTORY), drive_uri(destination))
                return
            except CommandFailed as exc:
                # The record's own syncs may still succeed, so this failure has its own window.
                now = time.monotonic()
                cutoff = cutoff or now + DRIVE_FAILURE_SECONDS
                if now >= cutoff:
                    raise JobFailure("drive_save_failed") from exc
                self._log("output upload failed; retrying")
                self._pause(HEARTBEAT_SECONDS, until=cutoff)

    def _preflight_and_work(self):
        self._check_dependency()
        if not self.uses_gpu:
            self.env["CUDA_VISIBLE_DEVICES"] = ""  # The cpu queue does not reserve the GPU.
        elif not self.env.get("CUDA_VISIBLE_DEVICES"):
            raise JobFailure("lsf_gpu_not_assigned")
        self._load_environment()
        snapshot = self._snapshot()
        try:
            self._publish(snapshot, deadline=time.monotonic() + SYNC_SECONDS)
        except CommandFailed as exc:
            raise JobFailure("drive_unwritable") from exc
        self.status["record_synced_at"] = snapshot["record_synced_at"]
        self._bind_drive_folder()
        self.wake_watch.clear()
        self.watch = threading.Thread(target=self._watch_record, daemon=True)
        self.watch.start()
        self._stage_inputs()
        gpu_wait = self.status["resources"]["gpu_wait_seconds"]
        gpu_deadline = time.monotonic() + gpu_wait if gpu_wait else None
        if self.uses_gpu:
            self._gpu_preflight(gpu_deadline, stage="cuda")
            checking_since = time.monotonic()
            self._cuda_preflight()
            if gpu_deadline is not None:  # It limits the wait for the GPU, not this check.
                gpu_deadline += time.monotonic() - checking_since
        with (self.record / "stdout.log").open("ab") as stdout, (self.record / "stderr.log").open("ab") as stderr:
            if self.uses_gpu:
                self._gpu_preflight(gpu_deadline, stage="command")
            self._state("running")
            try:
                code, _ = self._command(
                    ["bash", str(self.record / "command.sh")], output=stdout, errors=stderr,
                )
            except CommandFailed as exc:
                raise JobFailure("command_failed") from exc
        if code:
            raise JobFailure("command_failed", 128 - code if code < 0 else code)
        if self.status["outputs"]["drive_path"]:
            self._save_outputs(self.status["outputs"]["drive_path"])

    def _final_save(self, state, reason, code):
        if self.cancellation is not None:
            state, reason, code = "cancelled", "bkill", 128 + self.cancellation[0]
        destination = self.status["outputs"]["drive_path"]
        if (state == "completed" and destination
                and not any(path.is_file() for path in (self.run / OUTPUT_DIRECTORY).rglob("*"))):
            state, reason, code = "failed", "outputs_missing", 1
        while True:
            started = time.monotonic()
            cancelled = self.cancellation is not None
            if cancelled:
                state, reason, code = "cancelled", "bkill", 128 + self.cancellation[0]
                deadline = self.cancellation[1]
            else:
                deadline = started + SYNC_SECONDS
            snapshot = self._snapshot(state, reason=reason, exit_code=code)
            try:
                if state == "completed" and destination:
                    self._drive("check", "--one-way", str(self.run / OUTPUT_DIRECTORY), drive_uri(destination),
                                deadline=deadline)
                    snapshot["outputs"]["last_saved_at"] = utc_now()
                self._publish(snapshot, deadline=deadline, terminal=True, small=cancelled)
            except JobCancelled:
                continue
            except CommandFailed:
                if self.cancellation is not None and not cancelled:
                    continue
                if state == "completed":
                    delay = self._drive_retry_delay(started)
                    if delay is not None:
                        self._log("final Drive save failed; retrying")
                        with self.lock:
                            self.status["heartbeat_at"] = utc_now()
                            self._write()
                        with suppress(JobCancelled):
                            self._pause(delay)
                        continue
                    state, reason, code = "failed", "drive_save_failed", 1
                    continue  # A Drive record may still be writable when output checks fail.
                self._warn("final_record_not_saved")
                self._state(state, reason=reason, exit_code=code)
            else:
                self.status = snapshot
                self._write()
                if self.cancellation is not None and not cancelled:
                    self._log("bkill recorded after terminal status upload began")
            return code

    def execute(self):
        self.status = read_json(self.status_path)
        if (self.status["state"] != "submitted" or not self.status["lsf_job_id"]
                or self.status["lsf_job_id"] != self.env.get("LSB_JOBID")):
            raise ValueError("job does not match the recorded LSF submission")
        self._state("preflight")
        with ExitStack() as environment:
            state, reason, code = "completed", None, 0
            try:
                environment.enter_context(lease(self.root / ".bootstrap.lock", shared=True))
                self._preflight_and_work()
            except JobCancelled:
                pass  # The first signal and its deadline are handled by finalization.
            except JobFailure as exc:
                state, reason, code = exc.state, exc.reason, exc.exit_code
            except BlockingIOError:
                state, reason, code = "failed", "environment_busy", 1
            except (OSError, ValueError) as exc:
                operation = traceback.extract_tb(exc.__traceback__)[-1].name
                print(f"meiji-ia run data error in {operation}: {type(exc).__name__}", file=sys.stderr)
                state, reason, code = "failed", "run_storage_error", 1
            finally:
                self.stop_watch.set()
                self.wake_watch.set()
                if self.watch is not None:
                    self.watch.join()
            if self.watch_failure is not None:
                state, reason, code = self.watch_failure.state, self.watch_failure.reason, self.watch_failure.exit_code
                self.watch_failure = None
            self._state("finalizing")
            try:
                return self._final_save(state, reason, code)
            finally:
                if self.scratch is not None:
                    shutil.rmtree(str(self.scratch), ignore_errors=True)


def main():
    root_arg, run_id = sys.argv[1:]
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("invalid run ID")
    root = Path(root_arg)
    require_private_root(root)
    job = Job(root, run_id)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, job.cancel)
    signal.signal(signal.SIGUSR2, job.expire)
    with lease(job.run / ".lock", wait=True):
        return job.execute()


if __name__ == "__main__":
    sys.exit(main())
