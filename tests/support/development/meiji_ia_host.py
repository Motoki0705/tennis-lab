"""A stand-in meiji-ia and its WSL client.

Git, rsync and the control scripts are real. LSF, the GPU, Drive and SSH are fake.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import venv
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REMOTE = Path(".agents/skills/tennis-meiji-ia/scripts/remote")
DRIVE = Path(".agents/skills/tennis-drive")

STAND_INS = r"""
import hashlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
from pathlib import Path

test = Path(os.environ["TENNIS_MEIJI_IA_BASE"])
root = test / "root"
name = Path(sys.argv[0]).name
args = sys.argv[1:]
records = list((root / "runs").glob("*/record/status.json"))
state = json.loads(records[0].read_text())["state"] if len(records) == 1 else None
scenario = os.environ.get("TEST_SCENARIO", "")
lsf = json.loads((test / "lsf.json").read_text()) if (test / "lsf.json").exists() else {}


def lsf_state(job):
    # Jobs wait until a test says otherwise. A PID stands for a job that runs as its process.
    value = lsf.get(job, "PEND")
    if isinstance(value, int):
        status = Path(f"/proc/{value}/stat")
        return "RUN" if status.exists() and status.read_text().split()[2] != "Z" else "EXIT"
    return value


if name == "bsub":
    with (test / "bsub-calls").open("a") as calls:
        calls.write(json.dumps(args) + "\n")
    (test / "bsub.json").write_text(json.dumps(args))
    job = 122 + len((test / "bsub-calls").read_text().splitlines())
    if scenario == "bsub_unanswered":  # LSF has the job, but its answer is lost.
        sys.exit("Failed in an LSF library call")
    print(f"Job <{job}> is submitted to queue <{args[args.index('-q') + 1]}>.")
elif name == "bjobs" and "-u" in args:
    if not (test / "gpu-queue").exists():
        sys.exit("No unfinished job found in queue <gpu>")
    print((test / "gpu-queue").read_text(), end="")
elif name == "bjobs" and "-J" in args:
    job = args[args.index("-J") + 1]
    if job not in lsf:
        sys.exit(f"Job <{job}> is not found")
    print("123", lsf_state(job))
elif name == "bjobs":
    for record in sorted(test.glob("*/runs/*/record/status.json")):
        print(lsf_state(record.parents[1].name), "tl-" + record.parents[1].name)
    print("RUN unrelated job")
elif name == "bkill":
    run = next(record.parents[1].name for record in records if json.loads(record.read_text())["lsf_job_id"] == args[0])
    if isinstance(lsf.get(run), int):
        os.kill(lsf[run], signal.SIGINT)
        os.kill(lsf[run], signal.SIGTERM)
    else:
        (test / "lsf.json").write_text(json.dumps({**lsf, run: "EXIT"}))
elif name == "bqueues":
    print("gpu Open:Active\ncpu Open:Active")
elif name == "quota":
    print("Disk quotas\nFilesystem blocks quota limit grace\nserver:/homes/somebody 1000000 5000000 6000000")
    if os.environ.get("TEST_SHARE_QUOTA") != "none":  # KiB
        print("server:/share 1000", os.environ.get("TEST_SHARE_QUOTA", "9000000"), "9900000")
elif name == "df" and "--output=source,avail" in args:
    assert Path(args[-1]) == test
    print("Filesystem Avail\nserver:/share", os.environ.get("TEST_SHARE_FREE", "20000000000"))
elif name == "df":
    print("Avail Used\n" + os.environ.get("TEST_DISK_FREE", "200000000000"), "1000000000000")
elif name == "du":
    print("3000000000", args[-1])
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
        print("user account\nhostname 127.0.0.1\nport " + os.environ["TEST_PORT"])
        sys.exit()
    with (test / "ssh-calls").open("a") as calls:
        calls.write("ssh\n")
    plan = json.loads((test / "ssh-plan.json").read_text()) if (test / "ssh-plan.json").exists() else []
    if plan:
        (test / "ssh-plan.json").write_text(json.dumps(plan[1:] if len(plan) > 1 else plan))
    outcome = plan[0] if plan else "ok"
    if outcome == "job":  # The queued job runs to its end while nobody is connected.
        subprocess.run(["bash", "-c", json.loads((test / "bsub.json").read_text())[-1]], check=False)
    if outcome in {"down", "job"}:
        sys.exit(255)
    if outcome == "early":  # A status request overtakes a submission that has not created its run yet.
        print(json.dumps({"runs": [], "unreadable": [], "lsf_answered": True}))
        sys.exit()
    command = args[args.index("meiji-ia") + 1:]
    if command == ["python3 -Es -"]:
        command = [sys.executable, "-Es", "-"]
    if outcome == "dropped":  # The host finishes the work, but nobody hears of it.
        subprocess.run(command, stdout=subprocess.DEVNULL, check=False)
        sys.exit(255)
    os.execvp(command[0], command)
elif name == "rclone":
    valued = {"--config", "--retries", "--low-level-retries", "--include", "--transfers", "--checkers", "--tail",
              "--max-depth", "--drive-root-folder-id"}
    flags, vals = {}, []
    words = iter(args)
    for word in words:
        if word in valued:
            flags.setdefault(word, []).append(next(words))
        elif word.startswith("--"):
            flags[word] = True
        else:
            vals.append(word)
    operation, *vals = vals

    def path(uri):
        if "--drive-root-folder-id" in flags:
            folder, = flags["--drive-root-folder-id"]
            assert uri.startswith("gdrive:")
            remote = json.loads((root / "runs" / folder / "record/status.json").read_text())["drive_record"]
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
    if (test / "drive-full").exists() and operation in {"copy", "copyto"} and not vals[0].startswith("gdrive:"):
        sys.exit(1)
    if (test / "drive-disconnected").exists():
        with (test / "drive-retries").open("a") as log:
            log.write(operation + "\n")
        sys.exit(1)
    if operation == "copy" and vals[0].startswith("gdrive:"):
        source, target = path(vals[0]), Path(vals[1])
        for pattern in flags["--include"]:
            for item in source.glob(pattern.lstrip("/")):
                (target / item.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, target / item.relative_to(source))
    elif operation == "copy":
        if scenario == "cancel_before_status" and state == "finalizing" and not (test / "signal-sent").exists():
            (test / "signal-sent").touch()
            interrupt_supervisor()
        target = path(vals[1])
        if target.relative_to(test / "drive").parts[0] == "outputs" and scenario == "outputs_refused":
            sys.exit(1)
        if target.relative_to(test / "drive").parts[:2] == ("operations", "meiji-ia"):
            with (test / "record-copies.jsonl").open("a") as log:
                log.write(json.dumps({"state": state, "checksum": "--checksum" in args,
                                      "no_traverse": "--no-traverse" in args}) + "\n")
        shutil.copytree(vals[0], target, dirs_exist_ok=True)
    elif operation == "copyto" and vals[0].startswith("gdrive:"):
        source, dest = path(vals[0]), Path(vals[1])
        if not source.exists():
            sys.exit(4)
        dest.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if source.is_dir() else shutil.copyfile)(source, dest)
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
            if next_state == "completed" and scenario == "limit_during_status":
                os.kill(os.getppid(), signal.SIGUSR2)
            if next_state == "completed" and scenario in {"cancel_during_status", "cancel_during_failed_status"}:
                interrupt_supervisor()
                if scenario == "cancel_during_failed_status":
                    sys.exit(1)
        shutil.copyfile(source, dest)
    elif operation == "cat":
        value = path(vals[0])
        if not value.is_file():
            sys.exit(1)
        data = value.read_bytes()
        sys.stdout.buffer.write(data[-int(flags["--tail"][0]):] if "--tail" in flags else data)
    elif operation == "lsf":
        print("test/")
    elif operation == "lsjson" and "--hash" in flags:
        folder = path(vals[0])
        print(json.dumps([
            {"Path": str(item.relative_to(folder)), "Hashes": {"md5": hashlib.md5(item.read_bytes()).hexdigest()}}
            for pattern in flags["--include"] for item in folder.glob(pattern.lstrip("/"))
        ]))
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
    elif operation == "size":
        if "missing" in vals[0]:
            sys.exit(3)
        print(json.dumps({"count": 1, "bytes": 5}))
    elif operation == "deletefile":
        path(vals[0]).unlink(missing_ok=True)
    else:
        sys.exit(f"unsupported rclone operation: {operation}")
"""

JOB_PYTHON = r"""
import os
import runpy
import sys
from pathlib import Path

script = Path(sys.argv[2])
if script.name not in {"lsf_job.py", "control.py"}:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
sys.path.insert(0, str(script.parent))
import records

records.TEMP_ROOT = Path(os.environ["TENNIS_MEIJI_IA_BASE"]) / "local"
if script.name == "control.py":
    sys.argv = sys.argv[2:]
    runpy.run_path(str(script), run_name="__main__")
    sys.exit()
import lsf_job
import probes

# Inject timings and a PID owner in the stand-in launcher, without runtime overrides.
lsf_job.POLL_SECONDS = 0.02
lsf_job.GPU_SAMPLE_SECONDS = 0
lsf_job.GPU_RECHECK_SECONDS = 0.05
lsf_job.HEARTBEAT_SECONDS = 0.25
lsf_job.DRIVE_FAILURE_SECONDS = 1.0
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
elif scenario in {"slow_load_environment", "slow_cuda_preflight", "long_cuda_preflight"}:
    # A busy share: the check does not finish in time, or it takes ten minutes and passes.
    speed, _, name = scenario.partition("_")
    check = getattr(lsf_job.Job, "_" + name)

    class Clock:
        spent = 0.0
        sleep = staticmethod(lsf_job.time.sleep)

        def monotonic(self, real=lsf_job.time.monotonic):
            return real() + self.spent

    def slowly(job):
        if speed == "slow":
            lsf_job.ENVIRONMENT_SECONDS = 0.2 if name == "cuda_preflight" else 0
        check(job)
        lsf_job.time.spent = 600.0

    lsf_job.time = Clock()
    setattr(lsf_job.Job, "_" + name, slowly)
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

# Replace the waits between polls. The stand-in SSH decides what each poll sees.
CLI = r"""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import meiji_ia

meiji_ia.REPO = Path(sys.argv[2])
meiji_ia.time.sleep = lambda seconds: None
sys.argv = ["meiji_ia.py", *sys.argv[3:]]
sys.exit(meiji_ia.main())
"""


def write_script(path: Path, body: str) -> None:
    # The stand-ins need no site-packages, and a test starts dozens of them.
    path.write_text(f"#!{sys.executable} -ES\n" + body, encoding="utf-8")
    path.chmod(0o755)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], stderr=subprocess.PIPE, text=True, timeout=120,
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
        return subprocess.run(args, env={**self.env, **env}, text=True, capture_output=True, timeout=120)

    def wsl(self, *args: str, vpn: bool = True, **env: str) -> subprocess.CompletedProcess[str]:
        """Run scripts/meiji_ia.py in the WSL clone, where no server root is set."""
        environment = {key: value for key, value in {**self.env, **env}.items() if key != "TENNIS_MEIJI_IA_ROOT"}
        with socket.socket() as route:
            route.bind(("127.0.0.1", 0))
            if vpn:
                route.listen()
            environment["TEST_PORT"] = str(route.getsockname()[1])
            return subprocess.run(
                [sys.executable, "-c", CLI, str(REPO / "scripts"), str(self.clone), *args],
                env=environment, text=True, capture_output=True, timeout=120,
            )

    def cli(self, *args: str, vpn: bool = True, **env: str) -> tuple[int, dict]:
        response = self.wsl(*args, vpn=vpn, **env)
        assert response.stdout.startswith("{"), response.stderr
        report = json.loads(response.stdout)
        assert isinstance(report, dict)
        return response.returncode, report

    def submit(self, *args: str, command: tuple[str, ...], **env: str) -> tuple[dict, Path]:
        result = self.call(
            "bash", str(REPO / REMOTE / "submit.sh"), "--session", "test",
            "--commit", self.commit, "--provider", "codex", "--issue", "3092", *args, "--", *command, **env,
        )
        assert result.returncode == 0, result.stderr
        reply = json.loads(result.stdout)
        run = self.root / "runs" / reply["run_id"]
        before = self.status(run)
        assert before["state"] == "submitted"
        assert before["lsf_job_id"] == reply["lsf_job_id"]
        assert json.loads(self.remote_record(run).read_text()) == before
        return reply, run

    @property
    def clone(self) -> Path:
        return self.root.parent / "wsl"

    @property
    def queued(self) -> list[list[str]]:
        """Return the bsub arguments of every job so far."""
        calls = self.root.parent / "bsub-calls"
        return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []

    def run_job(self, number: int = -1, **env: str) -> subprocess.CompletedProcess[str]:
        """Run a queued job as LSF would, selected by its position in the queue."""
        number %= len(self.queued)
        result = self.call("bash", "-c", self.queued[number][-1], LSB_JOBID=str(123 + number), **env)
        self.finish_job(number, **env)
        return result

    def finish_job(self, number: int = -1, **env: str) -> None:
        """Run what LSF runs on the host after a job has left its slot."""
        job = self.queued[number]
        self.call("sh", "-c", job[job.index("-Ep") + 1], **env)

    def job_args(self) -> list[str]:
        args = json.loads((self.root.parent / "bsub.json").read_text())
        return ["bash", "-c", args[-1]]

    def set_lsf(self, **states: str | int) -> None:
        """Set LSF states by run ID or job name. A PID means running while it lives."""
        (self.root.parent / "lsf.json").write_text(json.dumps(states))

    def plan_ssh(self, *outcomes: str) -> None:
        """Set the outcomes of the next connections; the last one repeats."""
        (self.root.parent / "ssh-plan.json").write_text(json.dumps(outcomes))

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


def make_host(tmp_path: Path) -> Host:
    root, binaries, home = (tmp_path / name for name in ("root", "bin", "home"))
    for directory in (root, binaries, home, tmp_path / "local"):
        directory.mkdir(mode=0o700)
    config = home / ".config/tennis-lab/rclone-drive.conf"
    config.parent.mkdir(parents=True)
    config.touch(mode=0o600)
    env = {
        **os.environ, "PATH": f"{binaries}:{os.environ['PATH']}", "HOME": str(home),
        "TENNIS_MEIJI_IA_BASE": str(tmp_path), "TENNIS_MEIJI_IA_ROOT": str(root),
        "LSB_JOBID": "123", "CUDA_VISIBLE_DEVICES": "0",
    }
    for var in ("RCLONE_CONFIG", "TENNIS_LAB_DRIVE_REMOTE", "PYTHONPATH", "PYTHONHOME"):
        env.pop(var, None)
    stand_ins = binaries / "stand-ins"
    write_script(stand_ins, STAND_INS)
    for name in ("bsub", "bjobs", "bqueues", "bkill", "quota", "df", "du", "nvidia-smi", "rclone", "ssh"):
        (binaries / name).symlink_to(stand_ins)
    write_script(binaries / "python3", JOB_PYTHON)
    pinned = root / "opt/system/bin/rclone"
    pinned.parent.mkdir(parents=True)
    pinned.symlink_to(binaries / "rclone")
    for name in ("runs", "cache", "checkout"):
        (root / name).mkdir()
    checkout = root / "checkout"
    git(checkout, "init", "-q", "-b", "main")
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
    origin = tmp_path / "origin.git"
    git(tmp_path, "clone", "-q", "--bare", str(checkout), str(origin))
    git(tmp_path, "clone", "-q", str(origin), "wsl")
    git(checkout, "remote", "add", "origin", str(origin))
    git(checkout, "checkout", "--detach", base)
    git(checkout, "branch", "-D", "main")
    (root / "cache/environment-commit").write_text(base + "\n")
    (root / "cache/environment-inputs").write_bytes(subprocess.check_output(
        [sys.executable, str(REPO / REMOTE / "environment_inputs.py"), str(checkout), base], timeout=120,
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
        'import os\nimport time\nfrom pathlib import Path\nfrom types import SimpleNamespace\n'
        'if os.environ.get("TEST_SCENARIO") == "slow_cuda_preflight":\n'
        '    time.sleep(600)\n'
        'def device_name(index):\n'
        '    if os.environ.get("TEST_SCENARIO") == "gpu_after_cuda":\n'
        '        (Path(os.environ["TENNIS_MEIJI_IA_ROOT"]).parent / "gpu-occupied").touch()\n'
        '    return "Fake A100"\n'
        'cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=device_name)\n',
    )
    return Host(root, binaries, env, selected)
