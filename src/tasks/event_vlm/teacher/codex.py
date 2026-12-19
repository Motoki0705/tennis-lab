"""Run one new image-only Codex session per attempt and retain its receipt."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeVar

from pydantic import AwareDatetime, ValidationError

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.event_vlm.schema import NonNegativeInt, Record
from src.utils.io import load_json, write_json_atomic
from src.utils.paths import PROJECT_ROOT

from .planning import digest
from .prompts import Stage

T = TypeVar("T", bound=Record)
_RATE_LIMIT = re.compile(r"\b429\b|rate[ _-]limit|too many requests", re.IGNORECASE)
_RETRY_DELAYS_S = (10, 20, 40, 80)


@dataclass(frozen=True)
class CodexSettings:
    model: str
    effort: str
    service_tier: str
    cli_version: str

    @classmethod
    def from_checkout(cls) -> CodexSettings:
        path = PROJECT_ROOT / ".agents/ops/lib/agents.conf"
        needed = {
            "EVENT_VLM_CODEX_MODEL",
            "EVENT_VLM_CODEX_EFFORT",
            "EVENT_VLM_CODEX_SERVICE_TIER",
        }
        pins: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            key = line.partition("=")[0]
            if key in needed:
                fields = shlex.split(line, comments=True)
                if len(fields) != 1 or key in pins:
                    raise ValueError(f"Invalid or repeated Codex pin: {key}")
                pins[key] = fields[0].partition("=")[2]
        if pins.keys() != needed or not all(pins.values()):
            raise ValueError(f"Missing Codex pins in {path}")
        version = subprocess.check_output(["codex", "--version"], text=True).strip()
        return cls(
            pins["EVENT_VLM_CODEX_MODEL"],
            pins["EVENT_VLM_CODEX_EFFORT"],
            pins["EVENT_VLM_CODEX_SERVICE_TIER"],
            version,
        )


class Usage(Record):
    input_tokens: NonNegativeInt
    cached_input_tokens: NonNegativeInt | None = None
    cache_write_input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt
    reasoning_output_tokens: NonNegativeInt | None = None

    def model_post_init(self, context: Any) -> None:
        if (
            self.cached_input_tokens is not None
            and self.cached_input_tokens > self.input_tokens
        ):
            raise ValueError("Cached input counts are a subset of total input")


class Attempt(Record):
    attempt_id: str
    candidate_id: str
    stage: Stage
    started_at: AwareDatetime
    finished_at: AwareDatetime | None
    elapsed_s: float | None
    session_id: str | None
    exit_code: int | None
    rate_limited: bool
    retry_delay_s: int
    usage: Usage | None
    error: str | None
    prompt_sha256: str
    response_sha256: str | None
    code_commit: str
    recovered_from_error: str | None = None
    recovery_code_commit: str | None = None

    def row(self) -> dict[str, Any]:
        row: dict[str, Any] = self.model_dump(mode="json")
        usage = self.usage
        cached = usage.cached_input_tokens if usage else None
        row["uncached_input_tokens"] = (
            usage.input_tokens - cached
            if usage is not None and cached is not None
            else None
        )
        return row


@dataclass(frozen=True)
class Stream:
    session_id: str | None
    usage: Usage | None
    rate_limited: bool
    error: str | None
    final_message: str | None


def read_stream(events: Path, stderr: Path) -> Stream:
    sessions = []
    turns = []
    errors = []
    forbidden = []
    failed = False
    starts = 0
    parse_error = None
    final_message = None
    try:
        for line in events.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            kind = event["type"]
            if kind == "thread.started":
                sessions.append(event["thread_id"])
            elif kind == "turn.started":
                starts += 1
            elif kind == "turn.completed":
                # Keep the measured counters typed. The original event retains
                # any additional metrics reported by the CLI.
                turns.append(
                    Usage.model_validate(
                        {
                            key: value
                            for key, value in event["usage"].items()
                            if key in Usage.model_fields
                        }
                    )
                )
            elif kind in ("error", "turn.failed"):
                errors.append(line)
                failed |= kind == "turn.failed"
            elif kind in ("item.started", "item.updated", "item.completed"):
                item = event["item"]
                item_kind = item["type"]
                if item_kind not in ("agent_message", "reasoning"):
                    forbidden.append(item_kind)
                elif kind == "item.completed" and item_kind == "agent_message":
                    final_message = item["text"]
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        parse_error = f"Invalid Codex event stream: {exc}"
    stderr_text = (
        stderr.read_text(encoding="utf-8", errors="replace") if stderr.exists() else ""
    )
    rate_limited = bool(_RATE_LIMIT.search("\n".join([*errors, stderr_text])))
    session_id = (
        sessions[0] if len(sessions) == 1 and isinstance(sessions[0], str) else None
    )
    usage = turns[0] if len(turns) == 1 else None
    error = parse_error
    if forbidden:
        error = f"Visual session used forbidden tools: {sorted(set(forbidden))}"
    elif not error and (not session_id or starts != 1 or usage is None or failed):
        error = "Codex did not produce one successfully completed visual turn"
    return Stream(session_id, usage, rate_limited, error, final_message)


def _require_matching_response(path: Path, stream: Stream) -> None:
    response = path.read_bytes()
    if (
        not isinstance(stream.final_message, str)
        or response.decode("utf-8").strip() != stream.final_message.strip()
    ):
        raise ValueError(f"Saved response differs from the completed event: {path}")


def codex_command(
    settings: CodexSettings, workspace: Path, images: list[Path], result: Path
) -> list[str]:
    return [
        "codex",
        "--disable",
        "daemon_auto_start",
        "--disable",
        "multi_agent",
        "--disable",
        "multi_agent_v2",
        "--disable",
        "shell_tool",
        "--disable",
        "memories",
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--cd",
        str(workspace),
        "--model",
        settings.model,
        "-c",
        f"model_reasoning_effort={json.dumps(settings.effort)}",
        "-c",
        f"service_tier={json.dumps(settings.service_tier)}",
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "skills.include_instructions=false",
        "--color",
        "never",
        "--json",
        "--output-schema",
        str(workspace / "response-schema.json"),
        "--output-last-message",
        str(result),
        *[part for image in images for part in ("--image", str(image))],
        "--",
        "-",
    ]


@dataclass(frozen=True)
class Codex:
    settings: CodexSettings
    code_commit: str
    timeout_s: int = 1200
    replay_only: bool = False

    def _reuse(
        self,
        path: Path,
        candidate_id: str,
        stage: Stage,
        request: dict[str, Any],
        parse: Callable[[Path], T],
    ) -> tuple[T, Attempt] | None:
        receipt_path = path / "attempt.json"
        started_path = path / "started.json"
        result = path / "response.json"
        events = path / "events.jsonl"
        if not any(
            item.exists() for item in (receipt_path, started_path, result, events)
        ):
            return None
        attempt = (
            Attempt.model_validate_json(receipt_path.read_bytes())
            if receipt_path.exists()
            else None
        )
        if (
            attempt is not None
            and attempt.response_sha256 is None
            and not (
                attempt.exit_code == 0
                and attempt.error is not None
                and attempt.error.startswith("Invalid Codex event stream:")
            )
        ):
            return None  # This attempted call already has a recorded failure.
        identity = {
            "attempt_id": f"{digest(candidate_id)}/{stage}/{path.name}",
            "candidate_id": candidate_id,
            "stage": stage,
        }
        if load_json(path / "request.json") != request:
            raise ValueError(f"Saved {stage} request differs for {candidate_id}")
        verify_file(path / "prompt.txt", request["prompt_sha256"])
        stream = read_stream(events, path / "stderr.log")
        if stream.error is not None:
            raise ValueError(
                f"Unverified saved {stage} attempt at {path}: {stream.error}"
            )
        _require_matching_response(result, stream)
        if attempt is not None:
            saved = attempt.model_dump()
            if (
                any(saved[key] != value for key, value in identity.items())
                or attempt.prompt_sha256 != request["prompt_sha256"]
                or attempt.session_id != stream.session_id
            ):
                raise ValueError(
                    f"Attempt receipt differs from its saved request or session: {path}"
                )
            if attempt.response_sha256 is not None:
                verify_file(result, attempt.response_sha256)
                if attempt.usage != stream.usage:
                    raise ValueError(
                        f"Attempt usage differs from its completed event: {path}"
                    )
                return parse(result), attempt
            recovery_error = attempt.error
        else:
            saved = load_json(started_path)
            if any(saved[key] != value for key, value in identity.items()):
                raise ValueError(
                    f"Saved start record differs from the attempted request: {path}"
                )
            started_at = datetime.fromisoformat(saved["started_at"])
            finished_at = datetime.fromtimestamp(events.stat().st_mtime, UTC)
            elapsed = (finished_at - started_at).total_seconds()
            if elapsed < 0:
                raise ValueError(
                    f"Completed event precedes the saved start record: {path}"
                )
            saved.update(
                started_at=started_at,
                finished_at=finished_at,
                elapsed_s=elapsed,
                session_id=stream.session_id,
                exit_code=None,
                retry_delay_s=0,
                prompt_sha256=request["prompt_sha256"],
            )
            recovery_error = "Missing attempt.json; finish time estimated from completed event log mtime"
        parsed = parse(result)
        recovered = Attempt.model_validate(
            {
                **saved,
                "usage": stream.usage,
                "rate_limited": stream.rate_limited,
                "error": None,
                "response_sha256": sha256_file(result),
                "recovered_from_error": recovery_error,
                "recovery_code_commit": self.code_commit,
            }
        )
        write_json_atomic(receipt_path, recovered.model_dump(mode="json"))
        return parsed, recovered

    def call(
        self,
        directory: Path,
        candidate_id: str,
        stage: Stage,
        prompt: str,
        images: tuple[Path, ...],
        response: type[T],
        check: Callable[[T], None] | None = None,
    ) -> tuple[T, Attempt]:
        schema = response.model_json_schema()
        request = {
            "prompt_sha256": digest(prompt),
            "schema_sha256": digest(json.dumps(schema, sort_keys=True)),
            "images": [sha256_file(image) for image in images],
            "settings": asdict(self.settings),
        }

        def parse(path: Path) -> T:
            value: T = response.model_validate_json(path.read_bytes())
            if check is not None:
                check(value)
            return value

        previous = sorted(directory.glob("attempt-*"))
        for path in previous:
            reused = self._reuse(path, candidate_id, stage, request, parse)
            if reused is not None:
                return reused
        if self.replay_only:
            raise ValueError(
                f"No verified archived {stage} response for {candidate_id}"
            )

        directory.mkdir(parents=True, exist_ok=True)
        invalid_retry = True
        rate_retries = iter(_RETRY_DELAYS_S)
        for number in range(
            len(previous) + 1, len(previous) + 2 + len(_RETRY_DELAYS_S) + 1
        ):
            path = directory / f"attempt-{number:05d}"
            path.mkdir()
            write_json_atomic(path / "request.json", request)
            (path / "prompt.txt").write_text(prompt, encoding="utf-8")
            result = path / "response.json"
            started_at = datetime.now(UTC)
            started = time.monotonic()
            attempt_id = f"{digest(candidate_id)}/{stage}/{path.name}"
            write_json_atomic(
                path / "started.json",
                {
                    "attempt_id": attempt_id,
                    "candidate_id": candidate_id,
                    "stage": stage,
                    "started_at": started_at.isoformat(),
                    "code_commit": self.code_commit,
                },
            )
            exit_code, error = self._invoke(path, prompt, images, schema)
            elapsed = time.monotonic() - started
            finished_at = datetime.now(UTC)
            stream = read_stream(path / "events.jsonl", path / "stderr.log")
            error = error or stream.error
            response_sha256 = None
            parsed = None
            invalid_response = False
            if error is None:
                try:
                    _require_matching_response(result, stream)
                    parsed = parse(result)
                    response_sha256 = sha256_file(result)
                except (OSError, ValidationError, ValueError) as exc:
                    error = f"Invalid structured response: {exc}"
                    invalid_response = True
            delay = next(rate_retries, 0) if error and stream.rate_limited else 0
            attempt = Attempt(
                attempt_id=attempt_id,
                candidate_id=candidate_id,
                stage=stage,
                started_at=started_at,
                finished_at=finished_at,
                elapsed_s=elapsed,
                session_id=stream.session_id,
                exit_code=exit_code,
                rate_limited=stream.rate_limited,
                retry_delay_s=delay,
                usage=stream.usage,
                error=error,
                prompt_sha256=request["prompt_sha256"],
                response_sha256=response_sha256,
                code_commit=self.code_commit,
            )
            write_json_atomic(path / "attempt.json", attempt.model_dump(mode="json"))
            if parsed is not None:
                return parsed, attempt
            if delay:
                time.sleep(delay)
            elif invalid_response and invalid_retry:
                invalid_retry = False
            else:
                raise RuntimeError(
                    f"{stage} failed for {candidate_id}: {error} ({path})"
                )
        raise AssertionError("Codex attempt accounting disagrees with retry limits")

    def _invoke(
        self, path: Path, prompt: str, images: tuple[Path, ...], schema: dict[str, Any]
    ) -> tuple[int | None, str | None]:
        env = {**os.environ}
        env.pop("CODEX_THREAD_ID", None)
        env.pop("CODEX_SESSION_ID", None)
        with TemporaryDirectory(prefix="tennis-event-teacher-", dir="/tmp") as temp:
            workspace = Path(temp)
            staged = []
            for index, source in enumerate(images):
                image = workspace / f"image-{index:02d}.png"
                shutil.copyfile(source, image)
                staged.append(image)
            write_json_atomic(workspace / "response-schema.json", schema)
            command = codex_command(
                self.settings, workspace, staged, path / "response.json"
            )
            with (
                (path / "events.jsonl").open("wb") as events,
                (path / "stderr.log").open("wb") as stderr,
            ):
                try:
                    proc = subprocess.run(
                        command,
                        cwd=workspace,
                        env=env,
                        input=prompt.encode(),
                        stdout=events,
                        stderr=stderr,
                        timeout=self.timeout_s,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    return None, f"Codex timed out after {self.timeout_s} seconds"
                except OSError as exc:
                    return None, f"Could not launch Codex: {exc}"
            return (
                proc.returncode,
                f"Codex exited {proc.returncode}" if proc.returncode else None,
            )


def collect_attempts(work: Path) -> list[Attempt]:
    attempts = []
    for started in sorted(work.glob("cases/*/*/attempt-*/started.json")):
        path = started.parent
        receipt = path / "attempt.json"
        if receipt.exists():
            attempts.append(Attempt.model_validate_json(receipt.read_bytes()))
            continue
        stream = read_stream(path / "events.jsonl", path / "stderr.log")
        attempts.append(
            Attempt.model_validate(
                {
                    **load_json(started),
                    "started_at": datetime.fromisoformat(
                        load_json(started)["started_at"]
                    ),
                    "finished_at": None,
                    "elapsed_s": None,
                    "session_id": stream.session_id,
                    "exit_code": None,
                    "rate_limited": stream.rate_limited,
                    "retry_delay_s": 0,
                    "usage": stream.usage,
                    "error": "Campaign interrupted before the attempt receipt",
                    "prompt_sha256": load_json(path / "request.json")["prompt_sha256"],
                    "response_sha256": None,
                }
            )
        )
    return attempts
