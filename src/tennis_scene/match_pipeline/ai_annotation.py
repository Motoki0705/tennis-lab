"""Annotate each synchronized clip with one Codex turn and a bounded retry."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Annotated, Any, Literal, TypeVar

from pydantic import AfterValidator, ConfigDict, Field, ValidationError

from src.tasks.base.annotation.contracts import Document, canonical_bytes
from src.tasks.base.annotation.telemetry.contracts import Usage
from src.tasks.base.annotation.worker_decision import WorkerDecision
from src.tasks.base.annotation.workers import isolation
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.outcome_gt.vocabulary import GroundTruthConfidence
from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4
from src.tennis_scene.ball_events.annotation import (
    LEGACY_NOTE_SOURCE,
    AnnotatedEvent,
    BallEventAnnotation,
    ExcludedEvent,
    ServeObservation,
    UnlabelableInterval,
)
from src.tennis_scene.ball_positions import (
    BallPositionCamera,
    BallPositionFrame,
    MatchBallPositions,
)
from src.tennis_scene.human_annotation.project import ClipScore
from src.tennis_scene.match_layout import MatchLayout, camera_filename
from src.tennis_scene.multiview_tracking.schema import PlayersPerSide, players_document
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    PreparedBallGeometry,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.tennis_service import ServiceState

from .annotation_audit import audit_annotation_logs
from .annotation_check import CHECK, annotation_check
from .deadline import announce_stage, stage_timeout_seconds
from .progress import MatchProgress, StageFailure, StageResult

_PROTOCOL = "src/tennis_scene/README.md#試合を追加する"
_SERVES = {"serve_overhead", "serve_underhand"}
_COORDINATES = {"observed", "interpolated", "estimated"}
DEFAULT_ANNOTATION_MODEL = "gpt-6.2-sol"
ANNOTATION_MODELS = (DEFAULT_ANNOTATION_MODEL, "gpt-6.1-sol")
_COMMAND_PROFILE = "match-annotation"
# The inherited Landlock policy owns file access. Only the command's network
# policy is applied here, so Codex can still connect to its model provider.
_COMMAND_PERMISSIONS = (
    "-c",
    f'default_permissions="{_COMMAND_PROFILE}"',
    "-c",
    f'permissions.{_COMMAND_PROFILE}.filesystem={{":root"="write"}}',
    "-c",
    f"permissions.{_COMMAND_PROFILE}.network.enabled=false",
)
# Install Landlock in a separate interpreter. The parent runs clip workers in threads.
_ISOLATION_BOOTSTRAP = """\
import runpy
import sys

source, *worker_args = sys.argv[1:]
runpy.run_path(source)["exec_private_worker"](*worker_args)
"""
_NETWORK_PROBE = """\
import socket
from pathlib import Path

for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
    try:
        with socket.socket(socket.AF_INET, kind):
            pass
    except PermissionError:
        continue
    raise SystemExit("An IP socket was permitted")
Path("annotation-sandbox-ready").touch()
"""
_END = Literal["near", "far"]
_Document = TypeVar("_Document", bound=Document)
_PRIVATE_EVIDENCE = re.compile(
    r"(?<![\w/])(?:/[^\s/]+/[^\s]+|[A-Za-z]:[\\/])|\b(?:match|clip|video)_\d+\b",
    re.IGNORECASE,
)


class ClipFacts(Document):
    clip: str
    fps: float = Field(gt=0)
    num_frames: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    cameras: dict[str, str]
    # Two counts, at y < 0 and y > 0, only for an imported annotation of a drill.
    players_per_side: Annotated[int | list[int], AfterValidator(players_document)]


class BallFrame(Document):
    frame: int = Field(ge=0)
    state: Literal[
        "observed",
        "interpolated",
        "estimated",
        "out_of_frame",
        "no_active_ball",
        "unknown",
    ]
    xy: tuple[float, float] | None


class Event(AnnotatedEvent):
    model_config = ConfigDict(extra="forbid")
    subtype: str = Field(json_schema_extra={"enum": list(EVENT_SUBTYPES_V4)})
    player_hint: _END | None
    in_point: bool


class Exclusion(ExcludedEvent):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["shot", "bounce", "net", "unknown"]
    cameras_checked: list[str]
    in_point: bool


class ServeAttempt(Document):
    serve_number: Literal[1, 2] | None
    replay_index: int | None = Field(ge=0)
    result: Literal["in", "fault", "let", "unknown"]
    fault_cause: Literal["net", "long", "wide", "long_wide", "other"] | None
    source_event_id: str | None


class Evidence(Document):
    cameras: list[str]
    frames: list[int]


class PointEstimate(Document):
    terminal_cause: TerminalCause
    cause_detail: str | None
    undetermined_reason: str | None
    deciding_contact_event_id: str | None
    terminal_event_id: str | None
    terminal_frame: int | None
    confidence: GroundTruthConfidence
    rationale: str = Field(min_length=1)
    evidence: Evidence
    serve_attempts: list[ServeAttempt]
    winner: Literal["server", "receiver"] | None
    winner_end: _END | None


class Annotation(Document):
    reference_camera: str
    ball: dict[str, list[BallFrame]]
    events: list[Event]
    excluded_events: list[Exclusion]
    unlabelable: list[UnlabelableInterval]
    notes: str
    point_outcome: PointEstimate


def _decode(raw: bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique)


def validate_annotation(path: Path, facts: ClipFacts) -> Annotation:
    if path.is_symlink() or not path.is_file():
        raise ValueError("annotation.json must be a regular file")
    return _validate_annotation(path.read_bytes(), facts)


def read_document(raw: bytes, model: type[_Document], name: str) -> _Document:
    """Parse a JSON document. An error names the fields and does not quote them."""
    try:
        _decode(raw)
        document: _Document = model.model_validate_json(raw)
    except ValidationError as error:
        errors = error.errors(
            include_input=False, include_url=False, include_context=False
        )
        raise ValueError(
            "; ".join(
                f"{'.'.join(map(str, row['loc'])) or name}: {row['msg']}"
                for row in errors[:12]
            )
        ) from None
    return document


def _validate_annotation(raw: bytes, facts: ClipFacts) -> Annotation:
    annotation = read_document(raw, Annotation, "annotation.json")
    check_annotation(annotation, facts)
    return annotation


def check_annotation(annotation: Annotation, facts: ClipFacts) -> None:
    """Compare a parsed annotation with the clip that it describes."""
    if annotation.ball.keys() != facts.cameras.keys():
        raise ValueError("ball: camera keys must match input.json")
    for camera, frames in annotation.ball.items():
        if len(frames) != facts.num_frames:
            raise ValueError(
                f"ball.{camera}: expected {facts.num_frames} rows, got {len(frames)}"
            )
        for index, row in enumerate(frames):
            field = f"ball.{camera}.{index}"
            if row.frame != index:
                raise ValueError(f"{field}.frame: expected {index}, got {row.frame}")
            if (row.xy is not None) != (row.state in _COORDINATES):
                raise ValueError(
                    f"{field}.xy: coordinates disagree with state {row.state}"
                )
            if row.xy is not None and not (
                0 <= row.xy[0] < facts.width and 0 <= row.xy[1] < facts.height
            ):
                raise ValueError(f"{field}.xy: position is outside the image")

    _validate_events(annotation, facts)


def _validate_attempts(attempts: list[ServeAttempt], events: dict[str, Event]) -> None:
    # An edited interval can begin on either serve or during a replay sequence.
    positions = {(ServiceState(1), False), (ServiceState(2), False)}
    seen = set()
    last = -1
    for attempt in attempts:
        if (attempt.serve_number is None) != (attempt.replay_index is None):
            raise ValueError("A service position requires both number and replay index")
        if attempt.serve_number is not None:
            positions = {
                (ServiceState(attempt.serve_number, attempt.replay_index), True)
                for p, exact in positions
                if p.number == attempt.serve_number
                and attempt.replay_index >= p.replay_index
                and (not exact or attempt.replay_index == p.replay_index)
            }
        if not positions or (
            attempt.fault_cause is not None and attempt.result != "fault"
        ):
            raise ValueError(
                "Service result, fault cause or numbering disagrees with the preceding attempt"
            )
        calls = ("let", "fault") if attempt.result == "unknown" else (attempt.result,)
        positions = {
            (following, exact or following.number != p.number)
            for p, exact in positions
            for call in calls
            if (following := p.next_attempt(call)) is not None
        }
        if attempt.source_event_id is not None:
            event = events.get(attempt.source_event_id)
            if (
                event is None
                or event.subtype not in _SERVES
                or not event.in_point
                or event.frame <= last
                or event.id in seen
            ):
                raise ValueError(
                    "Service evidence must name ordered, distinct serve events"
                )
            seen.add(event.id)
            last = event.frame


def _validate_events(annotation: Annotation, facts: ClipFacts) -> None:
    point = annotation.point_outcome
    items: tuple[Event | Exclusion, ...] = (
        *annotation.events,
        *annotation.excluded_events,
    )
    events = {event.id: event for event in annotation.events}
    cameras = facts.cameras.keys()
    if len({item.id for item in items}) != len(items):
        raise ValueError("events/excluded_events: IDs must be unique")
    if len({(event.frame, event.kind) for event in annotation.events}) != len(events):
        raise ValueError("events: duplicate frame and kind")
    if annotation.reference_camera not in cameras:
        raise ValueError("reference_camera: expected a camera from input.json")
    evidence_rows: list[tuple[Event | Exclusion, list[str]]] = [
        *((event, event.cameras) for event in annotation.events),
        *((event, event.cameras_checked) for event in annotation.excluded_events),
    ]
    for item, views in evidence_rows:
        if item.frame >= facts.num_frames or not cameras >= set(views):
            raise ValueError(
                f"events/excluded_events at frame {item.frame}: frame or camera is outside the clip"
            )
    for index, span in enumerate(annotation.unlabelable):
        if not 0 <= span.start <= span.end < facts.num_frames:
            raise ValueError(f"unlabelable.{index}: interval is outside the clip")

    terminal = events.get(point.terminal_event_id or "")
    contact = events.get(point.deciding_contact_event_id or "")
    if point.terminal_event_id is not None and (
        terminal is None
        or not terminal.in_point
        or terminal.frame != point.terminal_frame
    ):
        raise ValueError(
            "point_outcome.terminal_event_id: expected an in-point event at terminal_frame"
        )
    if point.deciding_contact_event_id is not None and (
        contact is None
        or contact.kind != "shot"
        or not contact.in_point
        or point.terminal_frame is not None
        and contact.frame > point.terminal_frame
        or point.terminal_cause == "double_fault"
        and contact.subtype not in _SERVES
    ):
        raise ValueError(
            "point_outcome.deciding_contact_event_id: expected a deciding shot before or at the end"
        )
    if (
        point.terminal_frame is not None
        and not 0 <= point.terminal_frame < facts.num_frames
    ):
        raise ValueError("point_outcome.terminal_frame: frame is outside the clip")
    if any(
        not 0 <= index < facts.num_frames for index in point.evidence.frames
    ) or not cameras >= set(point.evidence.cameras):
        raise ValueError("point_outcome.evidence: frame or camera is outside the clip")
    if (
        (point.terminal_cause == "unknown")
        != bool(point.undetermined_reason and point.undetermined_reason.strip())
        or point.terminal_cause == "unreturned"
        and point.cause_detail not in ("serve_ace", "rally_untouched")
        or point.terminal_cause == "other"
        and not re.fullmatch(r"[a-z][a-z0-9_]*", point.cause_detail or "")
        or point.terminal_cause not in ("unreturned", "other")
        and point.cause_detail is not None
    ):
        raise ValueError(
            "point_outcome: cause_detail or undetermined_reason disagrees with terminal_cause"
        )
    _validate_attempts(point.serve_attempts, events)
    server_ends = {
        event.player_hint
        for event in annotation.events
        if event.in_point and event.subtype in _SERVES and event.player_hint is not None
    }
    if len(server_ends) > 1 or (
        server_ends
        and point.winner is not None
        and point.winner_end is not None
        and (point.winner_end in server_ends) != (point.winner == "server")
    ):
        raise ValueError(
            "point_outcome.winner/winner_end: disagrees with the serve player_hint"
        )

    for field, description in [
        ("notes", annotation.notes),
        ("point_outcome.rationale", point.rationale),
        ("point_outcome.undetermined_reason", point.undetermined_reason or ""),
        *(
            (f"events.{i}.evidence", event.evidence)
            for i, event in enumerate(annotation.events)
        ),
        *(
            (f"excluded_events.{i}.reason", item.reason)
            for i, item in enumerate(annotation.excluded_events)
        ),
        *(
            (f"unlabelable.{i}.reason", item.reason)
            for i, item in enumerate(annotation.unlabelable)
        ),
    ]:
        if LEGACY_NOTE_SOURCE.search(description) or _PRIVATE_EVIDENCE.search(
            description
        ):
            raise ValueError(
                f"{field}: evidence contains a recording identifier or absolute path"
            )


def ball_positions(
    annotation: Annotation,
    clip: PreparedDatasetClip,
    facts: ClipFacts,
    model: dict[str, str],
) -> MatchBallPositions:
    return MatchBallPositions(
        schema_version=1,
        clip_id=clip.media.source.clip_id,
        created_by=model["model"],
        coordinate_system="native_pixels_top_left",
        width=facts.width,
        height=facts.height,
        fps=facts.fps,
        num_frames=facts.num_frames,
        metadata={
            "annotation": model,
            "media_sha256": dict(clip.inputs.media_sha256),
        },
        cameras={
            camera: BallPositionCamera(
                input_file=Path(facts.cameras[camera]).name,
                source=None,
                target=None,
                metadata=None,
                frames=[
                    BallPositionFrame(
                        frame=row.frame,
                        state=row.state,
                        xy=row.xy,
                        confidence=None,
                        reported_visibility=None,
                        support_frames=None,
                        time_seconds=None,
                        pts=None,
                        occlusion=None,
                        break_before=None,
                        notes=None,
                    )
                    for row in rows
                ],
            )
            for camera, rows in annotation.ball.items()
        },
    )


def materialize_events(
    layout: MatchLayout,
    clip: PreparedDatasetClip,
    workspace: Path,
    score: ClipScore | None,
    geometry: PreparedBallGeometry,
) -> StageResult:
    name = clip.inputs.record.clip_name
    source = clip.media.source
    saved = json.loads((workspace / f"{name}.receipt.json").read_bytes())
    positions = layout.ball_positions_json(name)
    if (
        geometry.alignment.camera_ids != source.camera_ids
        or geometry.provenance["ball_positions_sha256"]
        != saved["outputs"][positions.parent.name]
    ):
        raise ValueError(
            "AI annotation receipt disagrees with the prepared camera geometry"
        )
    annotation = Annotation.model_validate_json(canonical_bytes(saved["annotation"]))
    model = {key: saved["details"][key] for key in ("model", "effort")}
    point = annotation.point_outcome
    near = geometry.camera_sides[annotation.reference_camera]
    sides = {None: None, "near": near, "far": -near}
    reference = next(
        (
            event
            for event in annotation.events
            if event.id == point.deciding_contact_event_id
        ),
        None,
    )
    winner_team = None if score is None else score.winner
    consistent = (
        winner_team is not None
        and point.winner is not None
        and score is not None
        and ((score.server == winner_team) == (point.winner == "server"))
    )
    manifest = json.loads(clip.inputs.manifest_path.read_bytes())
    events = BallEventAnnotation.model_validate(
        {
            "schema_version": 1,
            "clip_id": source.clip_id,
            "created_by": model["model"],
            "fps": source.fps,
            "num_frames": source.num_frames,
            "media_sha256": clip.inputs.media_sha256,
            "player_hint_camera": annotation.reference_camera,
            "events": [
                {
                    **event.model_dump(exclude={"in_point"}),
                    "source_event_id": event.id,
                    "old_in_point": event.in_point,
                }
                for event in annotation.events
            ],
            "excluded_events": [
                {
                    **event.model_dump(exclude={"in_point", "kind"}),
                    "source_event_id": event.id,
                    "old_in_point": event.in_point,
                    "old_kind": event.kind,
                }
                for event in annotation.excluded_events
            ],
            "unlabelable": [item.model_dump() for item in annotation.unlabelable],
            "notes": annotation.notes,
            "point_outcome": {
                **point.model_dump(exclude={"winner", "winner_end"}),
                "created_by": model["model"],
                "annotation": model,
                "point_key": "point",
                "protocol": _PROTOCOL,
                "match_point_key": f"point@{manifest['global_start_sec']}-{manifest['global_end_sec']}",
                "winner_team": winner_team,
                "winner_side": sides[point.winner_end],
                "deciding_contact_side": sides[
                    None if reference is None else reference.player_hint
                ],
                "winner_consistency": "consistent" if consistent else "conflict",
                "terminal_time_s": None
                if point.terminal_frame is None
                else point.terminal_frame / source.fps,
                "serve_observations": [
                    ServeObservation(
                        source_event_id=attempt.source_event_id,
                        result=attempt.result,
                        fault_cause=attempt.fault_cause,
                    ).model_dump()
                    for attempt in point.serve_attempts
                    if attempt.source_event_id is not None
                ],
            },
        }
    )
    path = layout.ball_events_json(name)
    write_json_atomic(path, events.model_dump(mode="json"))
    return StageResult((path,), model)


def _workspace_inputs(facts: ClipFacts) -> dict[str, bytes]:
    root = Path(__file__).parent
    return {
        "input.json": facts.canonical_bytes() + b"\n",
        "schema.json": canonical_bytes(Annotation.model_json_schema()) + b"\n",
        "prompt.md": (root / "ai_annotation_prompt.md").read_bytes(),
        "SCHEMA.md": (root / "ai_annotation_schema.md").read_bytes(),
        "check": CHECK,
    }


def _prepare_media(work: Path, clip: PreparedDatasetClip, facts: ClipFacts) -> None:
    work.mkdir(exist_ok=True)
    media = work / "media"
    if work.is_symlink() or media.is_symlink():
        raise ValueError(
            "Annotation work and media directories must be physical directories"
        )
    media.mkdir(exist_ok=True)
    clip.inputs.snapshot.assert_unchanged()
    for video in clip.media.source.videos:
        copy = work / facts.cameras[video.camera_id]
        if copy.is_symlink():
            raise ValueError(
                f"Annotation media must be a physical copy: {video.camera_id}"
            )
        if not copy.exists() or dual_sha256(copy) != video.sha256:
            # Replace a damaged local copy without changing the source or the partial answer.
            copy.unlink(missing_ok=True)
            shutil.copyfile(video.path, copy)
        if dual_sha256(copy) != video.sha256:
            raise ValueError(
                f"Annotation media changed while copying: {video.camera_id}"
            )


def _private_worker_args(work: Path, command: Sequence[str]) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-c",
        _ISOLATION_BOOTSTRAP,
        str(Path(isolation.__file__).resolve()),
        str(work),
        *command,
    ]


def _sandbox_command(binary: str, command: Sequence[str]) -> list[str]:
    return [
        binary,
        *_COMMAND_PERMISSIONS,
        "sandbox",
        "--permission-profile",
        _COMMAND_PROFILE,
        "--",
        *command,
    ]


def _require_command_sandbox(binary: str, workspace: Path) -> None:
    """Verify the inherited file sandbox and Codex's command network sandbox."""
    with TemporaryDirectory(prefix=".sandbox-", dir=workspace) as temporary:
        work = Path(temporary)
        home = work / ".codex"
        home.mkdir()
        command = _sandbox_command(binary, [sys.executable, "-I", "-c", _NETWORK_PROBE])
        result = subprocess.run(
            _private_worker_args(work, command),
            cwd=work,
            env={"HOME": str(work), "CODEX_HOME": str(home), "PATH": os.defpath},
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode != 0 or not (work / "annotation-sandbox-ready").is_file():
            raise RuntimeError(
                f"Cannot isolate the network for Codex annotation commands "
                f"(sandbox probe exit {result.returncode}): {result.stderr.strip()}"
            )


def _invoke(
    command: list[str],
    work: Path,
    prompt: str,
    log: Path,
    stderr: Path,
    detail: dict[str, Any],
    limit: float,
    *,
    check_directory: Path,
) -> None:
    scratch = work / "tmp"
    if scratch.is_symlink():
        raise ValueError("Annotation tmp must be a physical directory")
    scratch.mkdir(exist_ok=True)
    marker = work / ".match-annotation-root"
    marker.unlink(missing_ok=True)
    marker.touch(exist_ok=False)
    start = monotonic()
    env = {
        **{
            key: os.environ[key]
            for key in ("LANG", "TZ", "OPENAI_API_KEY")
            if key in os.environ
        },
        "HOME": str(work),
        "PATH": f"{Path(sys.executable).parent}:{os.defpath}",
        "TMPDIR": str(scratch),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TENNIS_MATCH_CHECK_DIR": str(check_directory),
    }
    try:
        with (
            TemporaryDirectory(prefix=".codex-session-", dir=work) as session,
            log.open("x", encoding="utf-8") as stream,
            stderr.open("x", encoding="utf-8") as errors,
        ):
            home = isolation.private_work_home(
                Path(session),
                Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")),
            )
            env["CODEX_HOME"] = str(home)
            process = subprocess.Popen(
                _private_worker_args(work, command),
                cwd=work,
                env=env,
                text=True,
                stdin=subprocess.PIPE,
                stdout=stream,
                stderr=errors,
                process_group=0,
            )
            try:
                process.communicate(prompt, timeout=limit)
            except subprocess.TimeoutExpired:
                raise TimeoutError(
                    f"Codex exceeded the {limit:g}-second attempt deadline"
                ) from None
            finally:
                # Clean both timed-out workers and children left after normal exit.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                if process.stdin is not None and not process.stdin.closed:
                    process.stdin.close()
                detail["exit_code"] = process.wait(timeout=5)
    finally:
        detail["seconds"] = round(monotonic() - start, 3)

    turns = []
    messages = []
    failed = False
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("Codex emitted a non-object event")
            if event.get("type") == "turn.completed":
                turns.append(event.get("usage"))
            elif event.get("type") == "turn.failed":
                failed = True
            elif event.get("type") == "error":
                # Codex also reports a reconnection this way and goes on with the turn.
                messages.append(str(event.get("message")))
    if messages:
        detail["stream_errors"] = messages
    if len(turns) == 1 and isinstance(turns[0], dict):
        usage = Usage.model_validate(
            {k: turns[0][k] for k in Usage.model_fields if k in turns[0]}
        )
        detail["usage"] = usage.model_dump(exclude_none=True)
    if detail["exit_code"] != 0 or failed or len(turns) != 1 or not detail.get("usage"):
        last = f": {messages[-1]}" if messages else ""
        raise RuntimeError(
            f"Codex failed (exit {detail['exit_code']}, completed turns {len(turns)}, failed turn {failed}){last}"
        )


def _once(
    work: Path,
    inputs: dict[str, bytes],
    clip: PreparedDatasetClip,
    facts: ClipFacts,
    command: list[str],
    prompt: str,
    log: Path,
    stderr: Path,
    detail: dict[str, Any],
    limit: float,
) -> Annotation | None:
    # These files always describe the original request, including on a retry.
    for name, raw in inputs.items():
        path = work / name
        path.unlink(missing_ok=True)
        path.write_bytes(raw)
    (work / "check").chmod(0o700)
    _prepare_media(work, clip, facts)

    def validate(raw: bytes) -> None:
        _validate_annotation(raw, facts)

    try:
        with annotation_check(work, validate) as check_directory:
            _invoke(
                command,
                work,
                prompt,
                log,
                stderr,
                detail,
                limit,
                check_directory=check_directory,
            )
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        detail["reason"] = str(error)

    annotation = None
    try:
        annotation = validate_annotation(work / "annotation.json", facts)
        detail["check"] = "annotation.json is valid"
    except (OSError, ValueError) as error:
        detail["check"] = str(error)
        detail.setdefault("reason", "annotation.json failed validation")
    clip.inputs.snapshot.assert_unchanged()
    for video in clip.media.source.videos:
        media = work / facts.cameras[video.camera_id]
        if media.is_symlink() or dual_sha256(media) != video.sha256:
            detail["reason"] = f"Codex modified copied clip media: {video.camera_id}"
            break
    return annotation if "reason" not in detail else None


def _totals(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    usage: Counter[str] = Counter()
    for attempt in attempts:
        usage.update(attempt.get("usage", {}))
    return {
        "attempts": len(attempts),
        "usage": dict(usage),
        "seconds": round(sum(attempt.get("seconds", 0.0) for attempt in attempts), 3),
        "attempt_results": attempts,
    }


def _retry_note(detail: dict[str, Any]) -> str:
    # Diagnostics describe the validation location and rule rather than copying the answer.
    return (
        "\n\nThe previous attempt left its files in this directory. Reuse that work. "
        f"It failed: {detail['reason']}. ./check reported: {detail.get('check', 'input preparation failed')}"
    )


def _codex_command(binary: str, worker: WorkerDecision) -> list[str]:
    return [
        binary,
        *_COMMAND_PERMISSIONS,
        "--strict-config",
        "--disable",
        "daemon_auto_start",
        "--disable",
        "multi_agent",
        "exec",
        "-m",
        worker.agent_model,
        "-c",
        f"model_reasoning_effort={json.dumps(worker.agent_effort)}",
        "-c",
        'approval_policy="never"',
        "-C",
        ".",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "-c",
        "agents.enabled=false",
        "-c",
        "skills.include_instructions=false",
        "-c",
        'web_search="disabled"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        'project_root_markers=[".match-annotation-root"]',
        "--json",
        "-",
    ]


def clip_facts(
    clip: PreparedDatasetClip, players_per_side: PlayersPerSide
) -> ClipFacts:
    source = clip.media.source
    return ClipFacts(
        clip=clip.inputs.record.clip_name,
        fps=source.fps,
        num_frames=source.num_frames,
        width=source.size[0],
        height=source.size[1],
        cameras={
            camera: f"media/{camera_filename(camera)}" for camera in source.camera_ids
        },
        players_per_side=players_document(players_per_side),
    )


def save_annotation(
    layout: MatchLayout,
    workspace: Path,
    name: str,
    annotation: Annotation,
    ball: MatchBallPositions,
    *,
    model: dict[str, str],
    input_hash: str,
    details: dict[str, Any],
    logs: Sequence[Path] = (),
) -> StageResult:
    """Write the ball positions and the receipt that ``materialize_events`` reads."""
    positions = layout.ball_positions_json(name)
    receipt = workspace / f"{name}.receipt.json"
    write_json_atomic(positions, ball.model_dump(mode="json"))
    details = {
        **model,
        **details,
        "ball_states": {
            camera: dict(Counter(row.state for row in rows))
            for camera, rows in annotation.ball.items()
        },
        "events": dict(Counter(event.subtype for event in annotation.events)),
        "winner": annotation.point_outcome.winner,
        "winner_end": annotation.point_outcome.winner_end,
    }
    write_json_atomic(
        receipt,
        {
            "input_sha256": input_hash,
            "outputs": {positions.parent.name: dual_sha256(positions)},
            "annotation": annotation.model_dump(mode="json"),
            "details": details,
            "logs": [path.name for path in logs],
        },
    )
    return StageResult((positions, receipt, *logs), details)


def annotate_clip(
    layout: MatchLayout,
    clip: PreparedDatasetClip,
    workspace: Path,
    *,
    binary: str,
    worker: WorkerDecision,
    players_per_side: Literal[1, 2],
    limit: float,
) -> StageResult:
    name = clip.inputs.record.clip_name
    work = workspace / name
    receipt = workspace / f"{name}.receipt.json"
    positions = layout.ball_positions_json(name)
    facts = clip_facts(clip, players_per_side)
    inputs = _workspace_inputs(facts)
    command = _codex_command(binary, worker)
    recorded_command = [Path(binary).name, *command[1:]]
    isolation_sha256 = dual_sha256(Path(isolation.__file__))
    input_hash = document_digest(
        {
            "files": {key: sha256(raw).hexdigest() for key, raw in inputs.items()},
            "media": dict(clip.inputs.media_sha256),
            "manifest": clip.inputs.manifest_sha256,
            "command": recorded_command,
            "binary_sha256": dual_sha256(Path(binary)),
            "isolation_sha256": isolation_sha256,
        }
    )
    if work.is_symlink() or receipt.is_symlink():
        raise ValueError("Annotation work and receipt paths must be physical")
    if receipt.is_file():
        saved = json.loads(receipt.read_bytes())
        if saved["input_sha256"] != input_hash or saved["outputs"] != {
            positions.parent.name: dual_sha256(positions)
        }:
            raise ValueError(
                f"{name}: annotation receipt inputs or published files changed"
            )
        if work.exists():
            shutil.rmtree(work)
        return StageResult(
            (positions, receipt, *(workspace / log for log in saved["logs"])),
            saved["details"],
        )

    attempts = [
        json.loads(path.read_bytes())
        for path in sorted(
            workspace.glob(f"{name}.attempt-*.json"),
            key=lambda p: int(p.stem.rsplit("-", 1)[1]),
        )
    ]
    logs = sorted(workspace.glob(f"{name}.attempt-*.log.jsonl"))
    first = (
        max(
            [attempt["attempt"] for attempt in attempts]
            + [int(path.name.split(".")[1].removeprefix("attempt-")) for path in logs],
            default=0,
        )
        + 1
    )
    model = {"model": worker.agent_model, "effort": worker.agent_effort}
    prompt = inputs["prompt.md"].decode()
    if attempts and "reason" in attempts[-1]:
        prompt += _retry_note(attempts[-1])
    elif first > 1:
        prompt += (
            "\n\nThe previous run was interrupted. Reuse its files and run ./check."
        )

    work.mkdir(exist_ok=True)
    for number in range(first, first + 2):
        stem = f"{name}.attempt-{number}"
        log, stderr, run = (
            workspace / (stem + suffix) for suffix in (".log.jsonl", ".stderr", ".json")
        )
        detail: dict[str, Any] = {
            "attempt": number,
            "command": recorded_command,
            **model,
        }
        logs.append(log)
        attempts.append(detail)
        try:
            annotation = _once(
                work, inputs, clip, facts, command, prompt, log, stderr, detail, limit
            )
            if annotation is not None:
                ball = ball_positions(annotation, clip, facts, model)
        except (OSError, ValueError) as error:
            annotation = None
            detail["reason"] = str(error)

        write_json_atomic(run, detail)
        if annotation is None:
            prompt = inputs["prompt.md"].decode() + _retry_note(detail)
            continue

        kept_logs = [path for path in logs if path.is_file()]
        result = save_annotation(
            layout,
            workspace,
            name,
            annotation,
            ball,
            model=model,
            input_hash=input_hash,
            details={
                **_totals(attempts),
                "input_isolation": {
                    "method": "linux_landlock",
                    "sha256": isolation_sha256,
                },
                "command_network": {"profile": _COMMAND_PROFILE, "access": "disabled"},
                "log_audit": audit_annotation_logs(kept_logs),
            },
            logs=kept_logs,
        )
        shutil.rmtree(work)
        return result

    failure = attempts[-1]
    raise StageFailure(
        f"{failure['reason']}. {failure.get('check', '')}".rstrip(),
        {
            **model,
            **_totals(attempts),
        },
    )


@contextmanager
def annotate_beside(
    layout: MatchLayout,
    workspace: Path,
    progress: MatchProgress,
    *,
    binary: str,
    worker: WorkerDecision,
    players_per_side: Literal[1, 2],
    parallel: int,
) -> Iterator[Callable[[PreparedDatasetClip], None]]:
    """Annotate the clips given to the yielded function while the block goes on.

    The block is left once every clip was tried, with an error if one of them failed.
    An error in the block starts no further clip. Codex finishes those it works on.
    """
    if shutil.which("ffmpeg") is None:
        raise ValueError("ffmpeg is required for Codex annotation")
    workspace.mkdir(exist_ok=True)
    _require_command_sandbox(binary, workspace)
    limit = stage_timeout_seconds()

    def run(clip: PreparedDatasetClip) -> None:
        name = f"ai_annotation/{clip.inputs.record.clip_name}"
        try:
            # Two independently bounded attempts plus a window for validation and cleanup.
            progress.run(
                name,
                lambda: annotate_clip(
                    layout,
                    clip,
                    workspace,
                    binary=binary,
                    worker=worker,
                    players_per_side=players_per_side,
                    limit=limit,
                ),
                timeout_factor=3,
            )
        finally:
            announce_stage(name, timeout_factor=None)

    pool = ThreadPoolExecutor(max_workers=parallel)
    clips: dict[str, Future[None]] = {}

    def start(clip: PreparedDatasetClip) -> None:
        clips[clip.inputs.record.clip_name] = pool.submit(run, clip)

    try:
        yield start
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        print("ai_annotation: finishing only the clips in progress", flush=True)
        raise
    finally:
        # The clips keep deadlines of their own while this thread waits for them.
        announce_stage("ai_annotation", timeout_factor=None)
        pool.shutdown()
        announce_stage("ai_annotation")
    failures = [
        f"{name}: {error}"
        for name, clip in sorted(clips.items())
        if (error := clip.exception()) is not None
    ]
    if failures:
        raise ValueError("AI annotation failed: " + "; ".join(failures))
