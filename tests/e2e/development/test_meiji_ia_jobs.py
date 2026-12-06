"""Test the SSH and LSF entry points with real worktrees and stand-in host tools."""

from __future__ import annotations

import hashlib
import json
import os
import select
import signal
import socket
import subprocess
import sys
import venv
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.utils.configuration import PathResolver, PathRole, RuntimePathRoots

REPO = Path(__file__).resolve().parents[3]
REMOTE = Path(".agents/skills/tennis-meiji-ia/scripts/remote")
DRIVE = Path(".agents/skills/tennis-drive")
RUN = "20261001T123456Z-123a"

STAND_INS = r"""
import json
import os
import select
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

root = Path(os.environ["TENNIS_MEIJI_IA_ROOT"])
test = root.parent
name = Path(sys.argv[0]).name
args = sys.argv[1:]
records = list((root / "runs").glob("*/record/status.json"))
state = json.loads(records[0].read_text())["state"] if len(records) == 1 else None
scenario = os.environ.get("TEST_SCENARIO", "")
if name == "bsub":
    (test / "bsub.json").write_text(json.dumps(args))
    print("Job <123> is submitted to queue <gpu>.")
elif name == "bjobs":
    for record in records:
        run = record.parents[1].name
        print(f"123 DONE tl-{run}")
    print("456 RUN unrelated-job")
elif name == "bkill":
    pid = int(args[0])
    os.kill(pid, signal.SIGINT)
    os.kill(pid, signal.SIGTERM)
elif name == "bqueues":
    print("gpu Open:Active")
elif name == "nvidia-smi" and args[0].startswith("--query-gpu"):
    counter = test / "sample-count"
    samples = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(samples + 1))
    memory = 2049 if scenario == "memory" or (scenario == "clears" and samples < 3) else 2048
    busy = (scenario == "utilization" or (scenario == "transient" and samples % 3 != 1)
            or (scenario == "gpu_deadline" and samples < 3))
    utilization = 11 if busy else 10
    print(f"Test A100, {memory}, {utilization}, 42.5")
elif name == "nvidia-smi":
    if scenario == "foreign" or (scenario == "cancel" and state == "running") or (test / "gpu-occupied").exists():
        print("123456")
elif name == "ssh":
    if args[0] == "-G":
        print("hostname 127.0.0.1")
        print("port " + os.environ["TEST_PORT"])
    else:
        with (test / "ssh-calls").open("a") as calls:
            calls.write("ssh\n")
        if os.environ.get("TEST_SSH_DOWN"):
            sys.exit(255)
        os.execv(sys.executable, [sys.executable, *shlex.split(args[-1])[1:]])
elif name == "rclone":
    commands = {"copy", "copyto", "cat", "lsf", "lsjson", "check", "deletefile"}
    operation = next(arg for arg in args if arg in commands)
    vals = [arg for arg in args[args.index(operation) + 1:]
            if arg not in {"--checksum", "--no-traverse", "--one-way"}]

    def path(uri):
        if "--drive-root-folder-id" in args:
            assert args[args.index("--drive-root-folder-id") + 1] == records[0].parents[1].name
            assert uri.startswith("gdrive:")
            remote = json.loads(records[0].read_text())["drive_record"]
            return test / "drive" / remote / uri.split(":", 1)[1]
        assert uri.startswith("gdrive:tennis_lab/")
        return test / "drive" / uri.split("/", 1)[1]

    def interrupt_supervisor():
        fd = os.open(test / "signal-ack", os.O_RDWR | os.O_NONBLOCK)
        try:
            os.kill(os.getppid(), signal.SIGINT)
            assert select.select([fd], [], [], 3)[0] and os.read(fd, 1) == b"1"
        finally:
            os.close(fd)

    if (scenario == "drive_preflight" and state == "preflight") or (
        scenario == "drive_running" and state == "running"
    ):
        (test / "drive-disconnected").touch()
    if (test / "drive-disconnected").exists():
        with (test / "drive-retries").open("a") as log:
            log.write(operation + "\n")
        sys.exit(1)
    if operation == "copy":
        if scenario == "cancel_before_status" and state == "finalizing" and not (test / "signal-sent").exists():
            (test / "signal-sent").touch()
            interrupt_supervisor()
        target = path(vals[1])
        if target.relative_to(test / "drive").parts[:2] == ("operations", "meiji-ia"):
            with (test / "record-copies.jsonl").open("a") as log:
                log.write(json.dumps({"state": state, "checksum": "--checksum" in args,
                                      "no_traverse": "--no-traverse" in args}) + "\n")
        shutil.copytree(vals[0], target, dirs_exist_ok=True)
    elif operation == "copyto":
        source, dest = Path(vals[0]), path(vals[1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Refuse the terminal status to test failure after the record logs were copied.
        if dest.name == "status.json":
            next_state = json.loads(source.read_text())["state"]
            with (test / "drive-statuses").open("a") as log:
                log.write(next_state + "\n")
            if next_state == "completed" and scenario == "final_status":
                sys.exit(1)
            if next_state == "completed" and scenario in {"cancel_during_status", "cancel_during_failed_status"}:
                interrupt_supervisor()
                if scenario == "cancel_during_failed_status":
                    sys.exit(1)
        shutil.copyfile(source, dest)
    elif operation == "cat":
        value = path(vals[-1])
        if not value.is_file():
            sys.exit(1)
        data = value.read_bytes()
        sys.stdout.buffer.write(data[-int(vals[1]):] if vals[0] == "--tail" else data)
    elif operation == "lsf":
        folder = path(vals[0])
        for item in sorted(folder.glob("*/*/status.json")):
            print(item.relative_to(folder))
    elif operation == "lsjson":
        print(json.dumps([{"Name": item.name, "ID": item.name} for item in path(vals[-1]).iterdir()
                          if item.is_dir()]))
    elif operation == "check":
        expected = Path(vals[0])
        actual = path(vals[1])
        for item in expected.rglob("*"):
            if item.is_file() and (not (actual / item.relative_to(expected)).is_file()
                                   or item.read_bytes() != (actual / item.relative_to(expected)).read_bytes()):
                sys.exit(1)
    elif operation == "deletefile":
        path(vals[0]).unlink(missing_ok=True)
"""

JOB_PYTHON = r"""
import os
import sys
from pathlib import Path

if not sys.argv[2].endswith("/lsf_job.py"):
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
sys.path.insert(0, str(Path(sys.argv[2]).parent))
import lsf_job
import probes

# Inject timings and a PID owner in the stand-in launcher, without runtime overrides.
lsf_job.GPU_SAMPLE_SECONDS = 0
lsf_job.GPU_RECHECK_SECONDS = 0.05
lsf_job.HEARTBEAT_SECONDS = 0.25
lsf_job.DRIVE_FAILURE_SECONDS = 1.0
lsf_job.TEMP_ROOT = Path(os.environ["TENNIS_MEIJI_IA_ROOT"]).parent / "local"
probes.process_owner = lambda pid: os.getuid() + 1 if pid == 123456 else os.getuid()
scenario = os.environ.get("TEST_SCENARIO", "")
if scenario == "gpu_deadline":
    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

    lsf_job.time = Clock()
    lsf_job.POLL_SECONDS = 1
    lsf_job.GPU_SAMPLE_SECONDS = 1
    lsf_job.GPU_RECHECK_SECONDS = int(os.environ["TEST_GPU_RECHECK"])
    lsf_job.HEARTBEAT_SECONDS = 60
elif scenario.startswith("cancel_"):
    cancel = lsf_job.Job.cancel

    def notify(job, signum, frame):
        cancel(job, signum, frame)
        fd = os.open(job.root.parent / "signal-ack", os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, b"1")
        finally:
            os.close(fd)

    lsf_job.Job.cancel = notify
sys.argv = sys.argv[2:]
sys.exit(lsf_job.main())
"""

FETCH_INPUT = r"""
import json
import os
import sys
from pathlib import Path

_, src, dst, flag, pins = sys.argv[sys.argv.index("download-tree"):]
assert flag == "--manifest-pins"
assert Path(pins).read_text().strip() == "{}"
if os.environ.get("TEST_SCENARIO") == "inputs":
    sys.exit(3)
target = Path(dst)
target.mkdir(parents=True)
(target / "frame.txt").write_text("12345")
if os.environ.get("TEST_SCENARIO") == "gpu_during_input":
    (Path(os.environ["TENNIS_MEIJI_IA_ROOT"]).parent / "gpu-occupied").touch()
print(json.dumps({
    "source": src, "status": "completed", "verified": True, "reused": False,
    "total_files": 1, "total_bytes": 5,
    "expected_manifest_sha256": "a" * 64,
}))
"""


def _script(path: Path, body: str) -> None:
    path.write_text(f"#!{sys.executable}\n" + body, encoding="utf-8")
    path.chmod(0o755)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], stderr=subprocess.PIPE, text=True, timeout=5,
    ).strip()


def commit(repo: Path) -> str:
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
    return git(repo, "rev-parse", "HEAD")


@dataclass
class Host:
    root: Path
    binaries: Path
    env: dict[str, str]
    commit: str

    def call(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(args, env={**self.env, **env}, text=True, capture_output=True, timeout=8)

    def submit(self, *args: str, command: tuple[str, ...], **env: str) -> tuple[dict, Path]:
        result = self.call(
            "bash", str(REPO / REMOTE / "submit.sh"), "--session", "test",
            "--commit", self.commit, "--provider", "codex", "--issue", "3092", *args, "--", *command, **env,
        )
        assert result.returncode == 0, result.stderr
        reply = json.loads(result.stdout)
        assert reply["lsf_job_id"] == "123"
        run = self.root / "runs" / reply["run_id"]
        before = self.status(run)
        assert before["state"] == "submitted"
        assert json.loads(self.remote_record(run).read_text()) == before
        return reply, run

    def job_args(self) -> list[str]:
        args = json.loads((self.root.parent / "bsub.json").read_text())
        return ["bash", "-c", args[-1]]

    @staticmethod
    def status(run: Path) -> dict:
        value = json.loads((run / "record/status.json").read_text())
        assert isinstance(value, dict)
        return value

    @property
    def drive(self) -> Path:
        return self.root.parent / "drive"

    def remote_record(self, run: Path) -> Path:
        return self.drive / "operations/meiji-ia/test" / run.name / "status.json"


@pytest.fixture
def host(tmp_path: Path) -> Host:
    root, binaries, home = (tmp_path / name for name in ("root", "bin", "home"))
    for directory in (root, binaries, home, tmp_path / "local"):
        directory.mkdir(mode=0o700)
    config = home / ".config/tennis-lab/rclone-drive.conf"
    config.parent.mkdir(parents=True)
    config.touch(mode=0o600)
    env = {
        **os.environ, "PATH": f"{binaries}:{os.environ['PATH']}", "HOME": str(home),
        "TENNIS_MEIJI_IA_ROOT": str(root), "LSB_JOBID": "123", "CUDA_VISIBLE_DEVICES": "0",
    }
    for var in ("RCLONE_CONFIG", "TENNIS_LAB_DRIVE_REMOTE", "PYTHONPATH", "PYTHONHOME"):
        env.pop(var, None)
    stand_ins = binaries / "stand-ins"
    _script(stand_ins, STAND_INS)
    for name in ("bsub", "bjobs", "bqueues", "bkill", "nvidia-smi", "rclone", "ssh"):
        (binaries / name).symlink_to(stand_ins)
    _script(binaries / "python3", JOB_PYTHON)
    pinned = root / "opt/system/bin/rclone"
    pinned.parent.mkdir(parents=True)
    pinned.symlink_to(binaries / "rclone")
    for name in ("runs", "cache", "checkout"):
        (root / name).mkdir()
    checkout = root / "checkout"
    git(checkout, "init", "-q")
    (checkout / ".gitignore").write_text("outputs/\n")
    (checkout / "uv.lock").write_text("uv lock\n")
    (checkout / "setup.py").write_text("# CUDA build input\n")
    (checkout / "src").mkdir()
    code = checkout / "src/__init__.py"
    code.write_text('VERSION = "bootstrap"\n')
    env_script = checkout / REMOTE / "env.sh"
    env_script.parent.mkdir(parents=True)
    env_script.write_text(
        'export PATH="$TENNIS_MEIJI_IA_ROOT/venv/bin:$PATH"\n'
        'export PYTHONPATH="$TENNIS_MEIJI_IA_ROOT/ext"\n',
    )
    env_script.with_name("bootstrap.sh").write_bytes((REPO / REMOTE / "bootstrap.sh").read_bytes())
    env_script.with_name("environment_inputs.py").write_bytes((REPO / REMOTE / "environment_inputs.py").read_bytes())
    env_script.with_name("run_with_outputs.sh").write_bytes((REPO / REMOTE / "run_with_outputs.sh").read_bytes())
    (checkout / DRIVE / "references").mkdir(parents=True)
    (checkout / DRIVE / "references/manifest-pins.json").write_text("{}\n")
    (checkout / DRIVE / "scripts").mkdir()
    (checkout / DRIVE / "scripts/drive.py").write_text(FETCH_INPUT)
    base = commit(checkout)
    code.write_text('VERSION = "pinned"\n')
    selected = commit(checkout)
    git(checkout, "checkout", "--detach", base)
    (root / "cache/environment-commit").write_text(base + "\n")
    (root / "cache/environment-inputs").write_bytes(subprocess.check_output(
        [sys.executable, str(REPO / REMOTE / "environment_inputs.py"), str(checkout), base], timeout=5,
    ))
    (root / "cache/job-artifacts.sha256").touch()
    build = checkout / "outputs/dino_extension/build"
    build.mkdir(parents=True)
    (root / "cache/extension-path").write_text(str(build))
    (build / "build.json").write_text(json.dumps({"setup_inputs": {"sources": {"setup.py": "fake"}}}))
    venv.EnvBuilder(symlinks=True, with_pip=False).create(root / "venv")
    site = next((root / "venv").glob("lib/python*/site-packages"))
    (site / "editable.pth").write_text(str(checkout) + "\n")
    (site / "torch.py").write_text(
        'import os\nfrom pathlib import Path\nfrom types import SimpleNamespace\n'
        'def device_name(index):\n'
        '    if os.environ.get("TEST_SCENARIO") == "gpu_after_cuda":\n'
        '        (Path(os.environ["TENNIS_MEIJI_IA_ROOT"]).parent / "gpu-occupied").touch()\n'
        '    return "Fake A100"\n'
        'cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=device_name)\n',
    )
    return Host(root, binaries, env, selected)


def test_pins_git_import_and_publishes_input_and_output_receipts(host: Host) -> None:
    # An absolute script from another directory exercises the editable lookup,
    # independently of cwd-based Python import precedence.
    script = host.root.parent / "check_import.py"
    script.write_text(
        "import os, pathlib, src\n"
        'input_file = pathlib.Path(os.environ["TENNIS_MEIJI_IA_INPUT_DIR"], "data/test/frame.txt")\n'
        'target = pathlib.Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"], "M2-tool_call/raw.jsonl")\n'
        'target.parent.mkdir(parents=True)\n'
        'target.write_text(f"{src.VERSION}:{input_file.read_text()}")\n'
        'from hashlib import sha256\n'
        'target.with_name("SHA256SUMS").write_text(f"{sha256(target.read_bytes()).hexdigest()}  raw.jsonl\\n")\n'
        'print(src.VERSION)\n',
    )
    reply, run = host.submit(
        "--input", "data/test", "--outputs", "outputs/test/eval/sample", "--cpus", "1", "--wall-minutes", "720",
        command=("bash", str(REMOTE / "run_with_outputs.sh"), "bash", "-c",
                 'cd "$TENNIS_MEIJI_IA_INPUT_DIR" && python "$1"', "run", str(script)),
        TEST_SCENARIO="transient",
    )
    bsub = json.loads((host.root.parent / "bsub.json").read_text())
    assert bsub[:10] == [
        "-q", "gpu", "-gpu", "num=1:mode=exclusive_process:j_exclusive=yes", "-n", "1",
        "-R", "span[hosts=1] rusage[mem=65536]", "-J", "tl-" + run.name,
    ]
    assert bsub[-3:-1] == ["-W", "720"]
    worktrees = git(host.root / "checkout", "worktree", "list", "--porcelain")
    worktree_paths = [Path(line.removeprefix("worktree ")) for line in worktrees.splitlines() if line.startswith("worktree ")]
    source, = (path for path in worktree_paths if path.parent == run)
    roots = RuntimePathRoots.from_mapping(
        {
            "project_root": ".",
            "data_root": "data",
            "checkpoint_root": "ckpt",
            "artifact_root": "outputs",
            "output_root": "outputs",
            "cache_root": ".cache",
            "external_asset_root": "third_party",
        },
        repository_root=source,
    )
    assert PathResolver(roots).resolve(PathRole.PROJECT, "src/__init__.py").is_file()
    assert source == run / "checkout"
    assert git(source, "rev-parse", "HEAD") == host.commit
    (host.root / "checkout/src/__init__.py").write_text('VERSION = "edited"\n')
    result = host.call(*host.job_args(), TEST_SCENARIO="transient")
    assert result.returncode == 0, result.stderr
    value = host.status(run)
    assert value["resources"]["wall_minutes"] == 720
    assert [event["state"] for event in value["history"]] == ["submitted", "preflight", "running", "finalizing", "completed"]
    assert value["git"]["uv_lock_sha256"] == hashlib.sha256(b"uv lock\n").hexdigest()
    receipt, = value["inputs"]
    assert receipt["elapsed_seconds"] > 0
    assert {key: item for key, item in receipt.items() if key != "elapsed_seconds"} == {
        "drive_path": "data/test", "total_files": 1, "total_bytes": 5, "expected_manifest_sha256": "a" * 64,
        "status": "completed", "verified": True, "reused": False,
    }
    assert value["outputs"]["last_saved_at"]
    assert value["gpu"]["device"] == "Fake A100"
    assert value["gpu"]["peak_memory_mib"] == 2048
    published = host.drive / value["outputs"]["drive_path"] / "M2-tool_call"
    assert (published / "raw.jsonl").read_text() == "pinned:12345"
    assert (published / "SHA256SUMS").read_text() == f"{hashlib.sha256(b'pinned:12345').hexdigest()}  raw.jsonl\n"
    assert json.loads(host.remote_record(run).read_text()) == value
    log = host.remote_record(run).with_name("job.log").read_text()
    assert log.index("input download started: data/test") < log.index(
        f"input download completed in {receipt['elapsed_seconds']:.3f}s: data/test"
    )
    record_copies = [
        json.loads(line) for line in (host.root.parent / "record-copies.jsonl").read_text().splitlines()
    ]
    assert {"submitted", "preflight", "finalizing"} <= {copy["state"] for copy in record_copies}
    assert all(copy["checksum"] and copy["no_traverse"] for copy in record_copies)
    assert not list((host.root.parent / "local").glob("*/*"))
    result = host.call("bash", str(REPO / REMOTE / "cleanup.sh"), reply["run_id"])
    assert result.returncode == 0, result.stderr
    assert not source.exists()
    assert (run / "record/status.json").is_file()


def test_cleanup_also_accepts_the_legacy_src_worktree(host: Host) -> None:
    reply, run = host.submit(command=("true",))
    result = host.call(*host.job_args())
    assert result.returncode == 0, result.stderr
    legacy = run / "src"
    git(host.root / "checkout", "worktree", "move", str(run / "checkout"), str(legacy))

    result = host.call("bash", str(REPO / REMOTE / "cleanup.sh"), reply["run_id"])
    assert result.returncode == 0, result.stderr
    assert not legacy.exists()
    assert (run / "record/status.json").is_file()


@pytest.mark.parametrize("file", [
    Path("uv.lock"), Path("setup.py"), REMOTE / "bootstrap.sh",
    Path("scripts/ci_metrics/system_deps.py"),
    Path("src/utils/models/components/ops/compressed_time_local/added_kernel.cu"),
], ids=["lock", "setup", "cuda-rpm", "system-installer", "new-cuda-source"])
def test_incompatible_environment_refuses_before_bsub(host: Host, file: Path) -> None:
    checkout = host.root / "checkout"
    changed = checkout / file
    changed.parent.mkdir(parents=True, exist_ok=True)
    if file.name == "bootstrap.sh":
        previous = changed.read_text()
        modified = previous.replace("cuda-nvcc-13-2-13.2.86", "cuda-nvcc-13-2-13.2.87")
        assert modified != previous
        changed.write_text(modified)
    else:
        changed.write_text("changed\n")
    alternate = commit(checkout)
    result = host.call(
        "bash", str(REPO / REMOTE / "submit.sh"), "--session", "test", "--commit", alternate, "--", "true",
    )
    assert result.returncode == 1
    assert "separate root" in result.stderr
    assert not (host.root.parent / "bsub.json").exists()


@pytest.mark.parametrize("reason", ["foreign", "memory", "utilization"])
def test_gpu_busy_stops_before_workload(host: Host, reason: str) -> None:
    _, run = host.submit("--gpu-wait", "0s", command=("false",))
    result = host.call(*host.job_args(), TEST_SCENARIO=reason)
    assert result.returncode == 75, result.stderr
    value = host.status(run)
    assert value["state"] == value["reason"] == "gpu_busy"
    assert all(event["state"] != "running" for event in value["history"])
    blocked = {"foreign": "foreign_process", "memory": "memory", "utilization": "utilization"}
    assert value["gpu"]["preflight"]["blocked_by"] == [blocked[reason]]
    assert json.loads(host.remote_record(run).read_text()) == value


@pytest.mark.parametrize(("scenario", "stage"), [
    ("gpu_during_input", "cuda"), ("gpu_after_cuda", "command"),
])
def test_gpu_is_rechecked_after_input_and_cuda(host: Host, scenario: str, stage: str) -> None:
    _, run = host.submit("--input", "data/test", "--gpu-wait", "0s", command=("false",))
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    assert result.returncode == 75, result.stderr
    value = host.status(run)
    assert value["inputs"][0]["total_files"] == 1
    assert value["gpu"]["preflight"]["stage"] == stage
    assert value["gpu"]["preflight"]["blocked_by"] == ["foreign_process"]
    assert value["gpu"]["device"] == ("Fake A100" if stage == "command" else None)
    assert value["state"] == "gpu_busy"
    assert "running" not in [event["state"] for event in value["history"]]


@pytest.mark.parametrize(("recheck", "samples"), [("60", 3), ("2", 4)])
def test_gpu_sampling_never_accepts_a_result_from_the_wait_cutoff(
    host: Host, recheck: str, samples: int,
) -> None:
    _, run = host.submit("--gpu-wait", "5s", command=("true",))
    # The user leaves after the initial three samples. In the 2s recheck case
    # the first idle sample is at t=4s, too late to take two more before t=5s.
    result = host.call(*host.job_args(), TEST_SCENARIO="gpu_deadline", TEST_GPU_RECHECK=recheck)
    assert result.returncode == 75, result.stderr
    value = host.status(run)
    assert value["state"] == "gpu_busy"
    assert value["gpu"]["device"] is None
    assert "running" not in [event["state"] for event in value["history"]]
    assert int((host.root.parent / "sample-count").read_text()) == samples


def test_gpu_retry_starts_when_use_clears(host: Host) -> None:
    _, run = host.submit("--gpu-wait", "3s", command=("true",))
    result = host.call(*host.job_args(), TEST_SCENARIO="clears")
    assert result.returncode == 0, result.stderr
    value = host.status(run)
    assert value["state"] == "completed"
    assert value["gpu"]["preflight"]["blocked_by"] == []
    assert value["gpu"]["peak_memory_mib"] == 2049


@pytest.mark.parametrize(
    ("scenario", "reason"), [("drive_preflight", "drive_unwritable"), ("inputs", "inputs_missing")],
)
def test_failed_preflight_skips_command(host: Host, scenario: str, reason: str) -> None:
    _, run = host.submit("--input", "data/test", command=("false",))
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert value["state"] == "failed"
    assert value["reason"] == reason
    assert value["inputs"] == [{"drive_path": "data/test"}]
    assert "running" not in [event["state"] for event in value["history"]]
    assert not list((host.root.parent / "local").glob("*/*"))


def test_running_workload_is_stopped_after_continuous_drive_failure(host: Host) -> None:
    _, run = host.submit(command=("python", "-c", "import signal; signal.pause()"))
    result = host.call(*host.job_args(), TEST_SCENARIO="drive_running")
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert value["state"] == "failed"
    assert value["reason"] == "drive_save_failed"
    assert "completed" not in (host.root.parent / "drive-statuses").read_text()
    assert len((host.root.parent / "drive-retries").read_text().splitlines()) >= 2
    assert "running" in [event["state"] for event in value["history"]]


def test_completed_requires_declared_outputs_on_drive(host: Host) -> None:
    _, run = host.submit(
        "--outputs", "outputs/test/eval/sample",
        command=("bash", "-c", 'echo "local only" >"$TENNIS_MEIJI_IA_OUTPUT_DIR/result.txt"'),
    )
    result = host.call(*host.job_args())
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert value["state"] == "failed"
    assert value["reason"] == "drive_save_failed"
    assert value["outputs"]["last_saved_at"] is None
    assert json.loads(host.remote_record(run).read_text()) == value
    assert "completed" not in (host.root.parent / "drive-statuses").read_text()


def test_final_copy_includes_profile_summary_created_after_per_variant_publication(host: Host) -> None:
    script = host.root.parent / "profile.sh"
    script.write_text(
        '''set -euo pipefail
top="$TENNIS_MEIJI_IA_OUTPUT_DIR"
destination="$TENNIS_MEIJI_IA_DRIVE_OUTPUTS"
for mode in nonthinking thinking; do
    path="$top/$mode/M2-tool_call"
    mkdir -p "$path"
    printf '%s\\n' "$mode" > "$path/raw.jsonl"
    (cd "$path" && sha256sum raw.jsonl > SHA256SUMS)
    rclone copy --checksum --no-traverse "$top/$mode" "$destination/$mode"
done
mkdir "$top/M2-tool_call"
cd "$top"
sha256sum nonthinking/M2-tool_call/SHA256SUMS thinking/M2-tool_call/SHA256SUMS \\
    > M2-tool_call/profile-artifacts.sha256
cd M2-tool_call
sha256sum profile-artifacts.sha256 > SHA256SUMS
''',
    )
    _, run = host.submit(
        "--outputs", "outputs/test/eval/profile",
        command=("bash", str(REMOTE / "run_with_outputs.sh"), "bash", str(script)),
    )
    result = host.call(*host.job_args())
    assert result.returncode == 0, result.stderr
    status = host.status(run)
    assert status["state"] == "completed"
    assert status["outputs"]["last_saved_at"]
    assert json.loads(host.remote_record(run).read_text()) == status
    published = host.drive / status["outputs"]["drive_path"]
    for mode in ("nonthinking", "thinking"):
        assert (published / mode / "M2-tool_call/raw.jsonl").read_text() == f"{mode}\n"
    summary = published / "M2-tool_call/profile-artifacts.sha256"
    assert [line.split()[1] for line in summary.read_text().splitlines()] == [
        "nonthinking/M2-tool_call/SHA256SUMS", "thinking/M2-tool_call/SHA256SUMS",
    ]
    digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    assert summary.with_name("SHA256SUMS").read_text() == f"{digest}  profile-artifacts.sha256\n"


def test_terminal_status_must_reach_drive_before_local_completion(host: Host) -> None:
    _, run = host.submit(command=("printf", "finished\n"))
    result = host.call(*host.job_args(), TEST_SCENARIO="final_status")
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert value["state"] == "failed"
    assert value["reason"] == "drive_save_failed"
    assert json.loads(host.remote_record(run).read_text()) == value
    assert (host.remote_record(run).parent / "stdout.log").read_text() == "finished\n"
    assert (host.root.parent / "drive-statuses").read_text().count("completed") >= 2


def test_bkill_finalizes_once_and_saves_a_bounded_log(host: Host) -> None:
    fifo = host.root.parent / "ready"
    os.mkfifo(fifo)
    _, run = host.submit(command=(
        "python", "-c", "import signal, sys; print('x' * 250000, flush=True); "
        "open(sys.argv[1], 'w').write('ready'); signal.pause()", str(fifo),
    ))
    fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    with subprocess.Popen(
        host.job_args(), env={**host.env, "TEST_SCENARIO": "cancel"}, start_new_session=True,
    ) as job:
        try:
            assert select.select([fd], [], [], 5)[0]
            assert os.read(fd, 5) == b"ready"
            assert host.call(str(host.binaries / "bkill"), str(job.pid)).returncode == 0
            assert job.wait(timeout=5) in {130, 143}
        finally:
            os.close(fd)
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGTERM)
                job.wait(timeout=5)
    value = host.status(run)
    assert value["state"] == "cancelled"
    assert [event["state"] for event in value["history"]].count("finalizing") == 1
    assert (host.root.parent / "drive-statuses").read_text().splitlines().count("cancelled") == 1
    assert json.loads(host.remote_record(run).read_text()) == value
    assert (host.remote_record(run).parent / "stdout.tail.log").stat().st_size == 128 * 1024
    assert not list((host.root.parent / "local").glob("*/*"))


@pytest.mark.parametrize(("scenario", "state", "code"), [
    ("cancel_before_status", "cancelled", 130),
    ("cancel_during_status", "completed", 0),
    ("cancel_during_failed_status", "cancelled", 130),
])
def test_terminal_status_and_bkill_have_a_single_commit_order(
    host: Host, scenario: str, state: str, code: int,
) -> None:
    os.mkfifo(host.root.parent / "signal-ack")
    _, run = host.submit(command=("true",))
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    assert result.returncode == code, result.stderr
    value = host.status(run)
    assert value["state"] == state
    assert value["exit_code"] == code
    assert (run / "record/status.json").read_bytes() == host.remote_record(run).read_bytes()
    assert [event["state"] for event in value["history"]].count("finalizing") == 1
    log = (run / "record/job.log").read_text()
    assert ("bkill recorded after terminal status upload began" in log) == (state == "completed")
    if scenario == "cancel_before_status":
        assert "completed" not in (host.root.parent / "drive-statuses").read_text()


def _cli(host: Host, *args: str, **env: str) -> tuple[int, dict]:
    response = host.call(sys.executable, str(REPO / "scripts/meiji_ia.py"), *args, **env)
    return response.returncode, json.loads(response.stdout)


def test_doctor_reports_connection_and_server_preflight(host: Host) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
        # A bound non-listening port simulates the route being unavailable.
        code, report = _cli(host, "doctor", TEST_PORT=port)
        assert code == 1
        assert report["network"] == {"dns_resolved": True, "tcp_reachable": False, "ssh_connected": False}
        assert report["reason"] == "vpn_unavailable"
        assert not (host.root.parent / "ssh-calls").exists()
        sock.listen()
        code, report = _cli(host, "doctor", TEST_PORT=port)
        assert code == 0
        assert report["network"]["ssh_connected"] is True
        assert report["host"]["drive_writable"] is True
        assert report["host"]["root"] == {"exists": True, "mode": "0700"}
        assert report["host"]["environment"]["artifacts_match"] is True
        assert report["host"]["lsf_gpu_queue"] == "Open:Active"


def test_ssh_and_drive_status_keep_source_and_staleness_distinct(host: Host) -> None:
    local = host.root / "runs" / RUN / "record"
    local.mkdir(parents=True)
    value = {"schema_version": 1, "run_id": RUN, "session": "test", "state": "running",
             "heartbeat_at": (datetime.now(UTC) - timedelta(minutes=12)).isoformat()}
    (local / "status.json").write_text(json.dumps(value))
    (local / "stdout.log").write_text("last local line\n")
    remote = host.remote_record(local.parent)
    remote.parent.mkdir(parents=True)
    remote.write_text(json.dumps(value))
    (remote.parent / "stdout.log").write_text("last Drive line\n")
    code, result = _cli(host, "status", "--via", "drive", "--run-id", RUN, TEST_SSH_DOWN="1")
    assert code == 0
    assert result["source"] == "drive" and result["lsf_jobs"] is None
    assert result["runs"][0]["state"] == "unknown"
    assert result["runs"][0]["recorded_state"] == "running"
    assert result["runs"][0]["logs"]["stdout.log"] == ["last Drive line"]
    assert json.loads(remote.read_text())["state"] == "running"
    assert not (host.root.parent / "ssh-calls").exists()
    code, result = _cli(host, "status", "--via", "auto", "--run-id", RUN, TEST_SSH_DOWN="1")
    assert code == 0 and result["source"] == "drive"
    code, result = _cli(host, "status", "--via", "ssh", "--run-id", RUN)
    assert code == 0
    assert result["source"] == "ssh"
    assert result["lsf_jobs"] == [{"lsf_job_id": "123", "run_id": RUN, "state": "DONE"}]
    assert result["runs"][0]["logs"]["stdout.log"] == ["last local line"]
    value["state"] = "completed"
    remote.write_text(json.dumps(value))
    code, result = _cli(host, "status", "--via", "drive", "--run-id", RUN)
    assert code == 0 and result["runs"][0]["state"] == "completed"


def test_lsf_job_and_submit_switch_to_root_venv_when_host_python3_is_legacy(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    venv_python = root / "venv/bin/python"
    venv_python.parent.mkdir(parents=True)
    marker = tmp_path / "used.txt"
    _script(
        venv_python,
        (
            "import sys\n"
            f"open({str(marker)!r}, 'w', encoding='utf-8').write('venv:' + sys.argv[2])\n"
        ),
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _script(
        fake_bin / "python3",
        "import sys; sys.stderr.write('legacy host python3\\n'); sys.exit(1)\n",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TENNIS_MEIJI_IA_ROOT": str(root),
    }
    env.pop("TENNIS_MEIJI_IA_SUPERVISOR_PYTHON", None)

    for script_name, expected_target in (
        ("lsf_job.sh", "lsf_job.py"),
        ("submit.sh", "submission.py"),
    ):
        marker.unlink(missing_ok=True)
        done = subprocess.run(
            ["bash", str(REPO / REMOTE / script_name)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert marker.read_text(encoding="utf-8").endswith(expected_target)

    # Without venv/bin/python, legacy python3 must fail explicitly with exit code 2.
    venv_python.unlink()
    for script_name in ("lsf_job.sh", "submit.sh"):
        done = subprocess.run(
            ["bash", str(REPO / REMOTE / script_name)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 2
        assert "Python 3.10+" in done.stderr
