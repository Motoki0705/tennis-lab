"""Start an authenticated localhost engine for one bounded training-queue job."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import secrets
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from pydantic import TypeAdapter

from src.tasks.event_vlm.evaluation.tool_generation import structured_output_config
from src.tasks.event_vlm.schema import Nonempty, Record, Sha256
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathContractError,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

from .admission import queue_root, require_admission
from .profile import HOST, PROFILES, LaunchSpec, Port, VerifiedLaunch

QUEUE = ".agents/skills/training-queue/scripts/training_queue.sh"
DEFAULT_RUNTIME = Path.home() / ".local/share/tennis-lab/vllm-0.34.0/bin/python"


PATH_BOUNDARY = NonHydraPathBoundary(
    name="event_vlm.serving",
    fields=(
        BoundaryPathField(
            "plan",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "config",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "measure",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "python",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "reports",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            many=True,
            required=False,
        ),
        BoundaryPathField(
            "lease",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
    ),
)


class EngineLease(Record):
    port: Port
    api_key: Nonempty
    weight_format: Nonempty
    weights: dict[str, Sha256]
    base_sha256: Sha256
    adapter_sha256: dict[str, Sha256]
    profile_sha256: Sha256
    tokenizer: Path
    template_sha256: Sha256
    max_model_len: int
    queue_job: Nonempty
    expires_at: float
    startup_seconds: float
    bytes_on_disk: int
    process_started_monotonic: float | None = None
    base_files: dict[str, Sha256] = {}
    snapshot_files: dict[str, Sha256] = {}
    adapter_files: dict[str, dict[str, Sha256]] = {}

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}"


def server_command(plan: VerifiedLaunch, python: Path, port: int) -> list[str]:
    cfg = PROFILES.runtime
    command = [
        str(python),
        "-c",
        "from src.tasks.event_vlm.serving.engine.runtime import initialize_vllm; "
        "from vllm.entrypoints.cli.main import main; initialize_vllm(); main()",
        "serve",
        str(plan.model_path),
        "--host",
        HOST,
        "--port",
        str(port),
        "--served-model-name",
        plan.base_model_id,
        "--tokenizer",
        str(plan.tokenizer_path),
        "--chat-template",
        str(plan.tokenizer_path / cfg.chat_template),
        "--dtype",
        cfg.dtype,
        "--max-model-len",
        str(cfg.max_model_len),
        "--max-num-seqs",
        str(cfg.max_num_seqs),
        "--gpu-memory-utilization",
        str(cfg.gpu_memory_utilization),
        "--limit-mm-per-prompt",
        json.dumps(cfg.limit_mm_per_prompt),
        "--media-io-kwargs",
        json.dumps({"video": {"video_backend": cfg.video_loader, "num_frames": -1}}),
        "--mm-processor-cache-gb",
        "0",
        # The gateway renders prompts before enforcing the context limit.
        "--enable-scale-out",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        cfg.tool_call_parser,
        "--reasoning-parser",
        cfg.reasoning_parser,
        "--tool-parser-plugin",
        str(Path(__file__).with_name("qwen3_coder.py").resolve()),
        "--structured-outputs-config",
        json.dumps(structured_output_config(True, model="M2")),
    ]
    if cfg.enable_lora[plan.weight_format]:
        command += ["--enable-lora", "--max-lora-rank", str(cfg.max_lora_rank)]
        if plan.adapters:
            command += [
                "--lora-modules",
                *(f"{name}={asset}" for name, asset in plan.adapters.items()),
            ]
    return command


def _event(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, "time": time.time(), **fields}), flush=True)


def _stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


def _ready(
    process: subprocess.Popen[bytes],
    port: int,
    key: str,
    expected: set[str],
    deadline: float,
) -> None:
    client = build_opener(ProxyHandler({}))
    request = Request(
        f"http://{HOST}:{port}/v1/models", headers={"Authorization": f"Bearer {key}"}
    )
    while time.monotonic() < deadline:
        if (status := process.poll()) is not None:
            raise RuntimeError(f"vLLM exited during startup ({status})")
        try:
            with client.open(
                request, timeout=min(1.0, _remaining(deadline))
            ) as response:
                models = {row["id"] for row in json.load(response)["data"]}
        except (URLError, TimeoutError):
            time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
            continue
        if models != expected:
            raise RuntimeError(
                f"vLLM served {sorted(models)}, expected {sorted(expected)}"
            )
        return
    raise TimeoutError("vLLM failed to become ready within the job time limit")


def _gpu_observation(timeout: float = 5) -> dict[str, object]:
    try:
        sample = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"nvidia_smi_error": str(error)}
    return {"gpu_driver_used_mib": sample.stdout.strip()}


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("The engine job time limit expired")
    return remaining


_VERIFIED_LAUNCH = TypeAdapter(VerifiedLaunch)
_VERIFY_SCRIPT = """
import sys
from pydantic import TypeAdapter
from src.tasks.event_vlm.serving.engine.profile import LaunchSpec, VerifiedLaunch, prepare_launch

spec = LaunchSpec.model_validate_json(sys.stdin.buffer.read())
sys.stdout.buffer.write(TypeAdapter(VerifiedLaunch).dump_json(prepare_launch(spec)))
"""


def _verify_before_deadline(spec: LaunchSpec, deadline: float) -> VerifiedLaunch:
    _remaining(deadline)
    with subprocess.Popen(
        [sys.executable, "-c", _VERIFY_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as verifier:
        try:
            output, _ = verifier.communicate(
                spec.model_dump_json().encode(), timeout=_remaining(deadline)
            )
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            raise TimeoutError(
                "Weight verification exceeded the engine job time limit"
            ) from exc
        finally:
            if verifier.poll() is None:
                verifier.kill()
        if verifier.returncode != 0:
            raise RuntimeError(f"Weight verification failed ({verifier.returncode})")
    result: VerifiedLaunch = _VERIFIED_LAUNCH.validate_json(output)
    return result


def run_engine(args: argparse.Namespace) -> None:
    started = time.monotonic()
    deadline = started + args.duration
    queue_job = require_admission(queue_root())
    spec = LaunchSpec.model_validate_json(args.plan.read_bytes())
    args.lease.parent.mkdir(parents=True, exist_ok=True)
    with args.lease.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            plan = _verify_before_deadline(spec, deadline)
        except TimeoutError:
            _event(
                "engine_stopped",
                job=queue_job,
                reason="weight_verification_time_limit",
                elapsed_seconds=time.monotonic() - started,
            )
            raise
        template = plan.tokenizer_path / PROFILES.runtime.chat_template
        template_sha = _file_hash(template)
        profile_sha = _file_hash(Path(__file__).with_name("profiles.json"))
        profiles = PROFILES.model_dump(mode="json")
        if plan.registered_profiles:
            profiles["models"].update(
                {
                    name: profile.model_dump(mode="json")
                    for name, profile in plan.registered_profiles.items()
                }
            )
            profile_sha = hashlib.sha256(
                json.dumps(profiles, sort_keys=True).encode()
            ).hexdigest()
        weights = plan.weights
        adapters = plan.adapter_sha256
        _event(
            "engine_starting",
            job=queue_job,
            host=HOST,
            port=args.port,
            weights=weights,
            base_sha256=plan.base_sha256,
            adapter_sha256=adapters,
            chat_template_sha256=template_sha,
            format=plan.weight_format,
            profile_sha256=profile_sha,
            profiles=profiles,
            duration_seconds=args.duration,
            **_gpu_observation(min(5.0, _remaining(deadline))),
        )
        _remaining(deadline)
        key = secrets.token_urlsafe(32)
        env = dict(
            os.environ,
            VLLM_API_KEY=key,
            HF_HUB_OFFLINE="1",
            VLLM_ALLOW_RUNTIME_LORA_UPDATING="0",
        )
        command = server_command(plan, args.python, args.port)
        process_started_monotonic = time.monotonic()
        process = subprocess.Popen(command, env=env)
        reason = "failed"
        published = False
        try:
            _ready(process, args.port, key, set(weights), deadline)
            lease = EngineLease(
                port=args.port,
                api_key=key,
                weight_format=plan.weight_format,
                weights=weights,
                base_sha256=plan.base_sha256,
                adapter_sha256=adapters,
                profile_sha256=profile_sha,
                tokenizer=plan.tokenizer_path,
                template_sha256=template_sha,
                max_model_len=PROFILES.runtime.max_model_len,
                queue_job=queue_job,
                expires_at=time.time() + deadline - time.monotonic(),
                startup_seconds=time.monotonic() - started,
                bytes_on_disk=plan.bytes_on_disk,
                process_started_monotonic=process_started_monotonic,
                base_files=plan.base_files,
                snapshot_files=plan.snapshot_files,
                adapter_files=plan.adapter_files,
            )
            write_json_atomic(args.lease, lease.model_dump(mode="json"))
            published = True
            _event(
                "engine_ready",
                job=queue_job,
                startup_seconds=lease.startup_seconds,
                pid=process.pid,
                uri=lease.url,
                **_gpu_observation(min(5.0, _remaining(deadline))),
            )
            if args.measure is not None:
                command = [
                    sys.executable,
                    "-m",
                    "src.tasks.event_vlm.serving.engine",
                    "measure",
                    str(args.measure),
                ]
                remaining = max(0.0, deadline - time.monotonic())
                subprocess.run(command, timeout=remaining, check=True)
                reason = "measurement_complete"
            else:
                try:
                    status = process.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    reason = "time_limit"
                else:
                    raise RuntimeError(f"vLLM exited before the time limit ({status})")
        finally:
            if published:
                args.lease.unlink(missing_ok=True)
            _stop(process)
            _event(
                "engine_stopped",
                job=queue_job,
                reason=reason,
                elapsed_seconds=time.monotonic() - started,
                **_gpu_observation(),
            )


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def _port(value: str) -> int:
    port = _positive(value)
    if port > 65535:
        raise argparse.ArgumentTypeError("Port must be at most 65535")
    return port


def _interrupt(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("enqueue", "run"):
        serve = commands.add_parser(action)
        serve.add_argument("--plan", type=Path, required=True)
        serve.add_argument("--lease", type=Path, required=True)
        serve.add_argument("--duration", type=_positive, required=True)
        serve.add_argument("--port", type=_port, default=8001)
        serve.add_argument("--python", type=Path, default=DEFAULT_RUNTIME)
        serve.add_argument("--measure", type=Path)
        if action == "enqueue":
            serve.add_argument("--provider")
            serve.add_argument("--session")
            serve.add_argument("--issue", type=_positive)
            serve.add_argument("--idempotency-key")
    commands.add_parser("gateway").add_argument("--config", type=Path, required=True)
    commands.add_parser("measure").add_argument("config", type=Path)
    formats = commands.add_parser("compare-formats")
    formats.add_argument("--output", type=Path, required=True)
    formats.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    values = {
        key: value.expanduser().absolute()
        for key, value in vars(args).items()
        if isinstance(value, Path)
    }
    paths: dict[str, object] = dict(values)
    if args.action == "compare-formats":
        paths["reports"] = [path.expanduser().absolute() for path in args.reports]
    root: Path = PROJECT_ROOT
    output = values.get("lease") or values.get("output")
    roots = RuntimePathRoots(
        root, root, root, root, output.parent.resolve() if output else root, root, root
    )
    try:
        resolved = PATH_BOUNDARY.validate(
            paths, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
    except PathContractError as exc:
        parser.error(str(exc))
    vars(args).update(
        {name: resolved.declared(name).path for name in values if name != "python"}
    )
    if "python" in values:
        # Invoke the virtualenv link instead of its system interpreter target.
        args.python = values["python"]
    if args.action == "gateway":
        import uvicorn

        from ..gateway.config import GatewayConfig, load_app

        config = GatewayConfig.load(args.config)
        uvicorn.run(load_app(config), host=HOST, port=config.port, proxy_headers=False)
        return
    if args.action in ("measure", "compare-formats"):
        from ..fidelity import Measurement, compare_formats, measure

        if args.action == "compare-formats":
            write_json_atomic(
                args.output,
                compare_formats(
                    [entry.path for entry in resolved.declared_many("reports")]
                ),
            )
        elif not asyncio.run(
            measure(Measurement.model_validate_json(args.config.read_bytes()))
        ):
            raise SystemExit(1)
        return
    if args.action == "run":
        signal.signal(signal.SIGTERM, _interrupt)
        run_engine(args)
        return
    LaunchSpec.model_validate_json(args.plan.read_bytes())
    command = [
        sys.executable,
        "-m",
        "src.tasks.event_vlm.serving.engine",
        "run",
        "--plan",
        str(args.plan),
        "--lease",
        str(args.lease),
        "--duration",
        str(args.duration),
        "--port",
        str(args.port),
        "--python",
        str(args.python),
    ]
    if args.measure is not None:
        command += ["--measure", str(args.measure)]
    add = [
        "bash",
        QUEUE,
        "add",
        shlex.join(command),
        "--resource",
        "all",
        "--estimate-seconds",
        str(args.duration + 15),
        "--name",
        "event-vlm-serving",
    ]
    for option in ("provider", "session", "issue", "idempotency_key"):
        value = getattr(args, option)
        if value is not None:
            add += ["--" + option.replace("_", "-"), str(value)]
    subprocess.run(
        add,
        env=dict(os.environ, TRAINING_QUEUE_DIR=str(queue_root())),
        check=True,
    )
