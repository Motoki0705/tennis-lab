"""Infer detailed ball events and a point outcome on the original frame grid."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from pydantic import ConfigDict, Field

from src.tasks.base.annotation.contracts import Document
from src.tasks.base.annotation.telemetry.contracts import Usage
from src.tasks.base.annotation.worker_decision import WorkerDecision
from src.tasks.base.annotation.workers.command import codex_exec
from src.tasks.base.annotation.workers.isolation import private_home
from src.tasks.base.annotation.workers.supervisor import event_summary, exit_status
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.outcome_gt.vocabulary import GroundTruthConfidence
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)
from src.tennis_scene.ball_events.annotation import (
    LEGACY_NOTE_SOURCE,
    AnnotatedEvent,
    BallEventAnnotation,
    ExcludedEvent,
    ServeObservation,
    UnlabelableInterval,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.utils.io import write_json_atomic
from src.utils.tennis_service import ServiceState
from src.utils.video import RandomAccessVideoReader

from .progress import StageResult

PROTOCOL = "src/tennis_scene/README.md#試合を追加する"
_SERVES = {"serve_overhead", "serve_underhand"}
_ABSOLUTE_PATH = re.compile(r"""(?:^|\s)['"]?(?:/[^\s]+|[A-Za-z]:[\\/])""")


class Event(AnnotatedEvent):
    model_config = ConfigDict(extra="forbid")
    in_point: bool


class Exclusion(ExcludedEvent):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["shot", "bounce", "net", "unknown"]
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
    deciding_contact_side: Literal[-1, 1] | None
    terminal_event_id: str | None
    terminal_frame: int | None
    winner_side: Literal[-1, 1] | None
    winner_team: Literal["A", "B"] | None
    confidence: GroundTruthConfidence
    rationale: str = Field(min_length=1)
    evidence: Evidence
    winner_consistency: Literal["consistent", "conflict"]
    serve_attempts: list[ServeAttempt]


class EventEstimate(Document):
    player_hint_camera: str | None
    events: list[Event]
    excluded_events: list[Exclusion]
    unlabelable: list[UnlabelableInterval]
    notes: str
    point_outcome: PointEstimate


def _schema() -> dict:
    schema: dict = EventEstimate.model_json_schema()
    for value in (schema, *schema["$defs"].values()):
        if value.get("type") == "object":
            value["required"] = list(value["properties"])
    schema["$defs"]["Event"]["properties"]["subtype"]["enum"] = list(EVENT_SUBTYPES_V4)
    return schema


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


def make_annotation(
    estimate: EventEstimate,
    clip: PreparedDatasetClip,
    *,
    model: str,
    winner_team: str | None,
) -> BallEventAnnotation:
    source = clip.media.source
    point = estimate.point_outcome
    events = {event.id: event for event in estimate.events}
    terminal = (
        events.get(point.terminal_event_id)
        if point.terminal_event_id is not None
        else None
    )
    contact = (
        events.get(point.deciding_contact_event_id)
        if point.deciding_contact_event_id is not None
        else None
    )
    if (
        point.terminal_event_id is not None
        and (terminal is None or terminal.frame != point.terminal_frame)
        or point.deciding_contact_event_id is not None
        and (
            contact is None
            or contact.kind != "shot"
            or not contact.in_point
            or point.terminal_frame is not None
            and contact.frame > point.terminal_frame
            or point.terminal_cause == "double_fault"
            and contact.subtype not in _SERVES
        )
        or point.terminal_frame is not None
        and not 0 <= point.terminal_frame < source.num_frames
    ):
        raise ValueError(
            "Point evidence disagrees with the labeled events or original frame grid"
        )
    if any(
        not 0 <= index < source.num_frames for index in point.evidence.frames
    ) or not set(point.evidence.cameras) <= set(source.camera_ids):
        raise ValueError("Point evidence frame or camera is outside the clip")
    if (
        (point.terminal_cause == "unknown") != bool(point.undetermined_reason)
        or point.terminal_cause == "unreturned"
        and point.cause_detail not in ("serve_ace", "rally_untouched")
        or point.terminal_cause == "other"
        and not re.fullmatch(r"[a-z][a-z0-9_]*", point.cause_detail or "")
        or point.terminal_cause not in ("unreturned", "other")
        and point.cause_detail is not None
    ):
        raise ValueError(
            "Point cause requires its corresponding detail or uncertainty reason"
        )
    if winner_team is not None and (
        point.winner_team != winner_team or point.winner_side is None
    ):
        raise ValueError(
            "Point must preserve the confirmed winner and assign a winning court side"
        )

    _validate_attempts(point.serve_attempts, events)
    texts = (
        estimate.notes,
        point.rationale,
        point.undetermined_reason or "",
        *(event.evidence for event in estimate.events),
        *(event.reason for event in (*estimate.excluded_events, *estimate.unlabelable)),
    )
    if any(
        LEGACY_NOTE_SOURCE.search(value) or _ABSOLUTE_PATH.search(value)
        for value in texts
    ):
        raise ValueError("Event evidence contains a source name or an absolute path")

    manifest = json.loads(clip.inputs.manifest_path.read_text())
    observations = [
        ServeObservation(
            source_event_id=a.source_event_id,
            result=a.result,
            fault_cause=a.fault_cause,
        ).model_dump()
        for a in point.serve_attempts
        if a.source_event_id is not None
    ]
    annotation = BallEventAnnotation.model_validate(
        {
            **estimate.model_dump(
                exclude={"point_outcome", "events", "excluded_events"}
            ),
            "schema_version": 1,
            "clip_id": source.clip_id,
            "created_by": model,
            "fps": source.fps,
            "num_frames": source.num_frames,
            "media_sha256": clip.inputs.media_sha256,
            "events": [
                {
                    **event.model_dump(exclude={"in_point"}),
                    "source_event_id": event.id,
                    "old_in_point": event.in_point,
                }
                for event in estimate.events
            ],
            "excluded_events": [
                {
                    **event.model_dump(exclude={"in_point", "kind"}),
                    "source_event_id": event.id,
                    "old_in_point": event.in_point,
                    "old_kind": event.kind,
                }
                for event in estimate.excluded_events
            ],
            "point_outcome": {
                **point.model_dump(),
                "created_by": model,
                "point_key": "point",
                "protocol": PROTOCOL,
                "match_point_key": f"point@{manifest['global_start_sec']}-{manifest['global_end_sec']}",
                "terminal_time_s": None
                if point.terminal_frame is None
                else point.terminal_frame / source.fps,
                "serve_observations": observations,
            },
        }
    )
    clip.inputs.snapshot.assert_unchanged()
    return annotation


def contact_sheets(clip: PreparedDatasetClip, directory: Path) -> list[Path]:
    """About ten labeled samples per second from each synchronized view."""
    source = clip.media.source
    stride = max(1, round(source.fps / 10))
    frames = sorted({*range(0, source.num_frames, stride), source.num_frames - 1})
    paths = []
    width = min(640, source.size[0])
    height = round(source.size[1] * width / source.size[0])
    with ExitStack() as stack:
        readers = [
            stack.enter_context(RandomAccessVideoReader(video.path))
            for video in source.videos
        ]
        for offset in range(0, len(frames), 4):
            indices = frames[offset : offset + 4]
            canvas = np.zeros(
                (
                    ((len(readers) + 1) // 2) * (height + 24),
                    len(indices) * width * 2,
                    3,
                ),
                np.uint8,
            )
            for column, frame in enumerate(indices):
                for view, (camera, reader) in enumerate(
                    zip(source.camera_ids, readers, strict=True)
                ):
                    left = (2 * column + view % 2) * width
                    top = (view // 2) * (height + 24)
                    canvas[top + 24 : top + 24 + height, left : left + width] = (
                        cv2.resize(
                            reader.read(frame),
                            (width, height),
                            interpolation=cv2.INTER_AREA,
                        )
                    )
                    cv2.putText(
                        canvas,
                        f"{camera} frame {frame}",
                        (left + 3, top + 17),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
            path = directory / f"frames-{indices[0]:06d}.jpg"
            if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError("Could not write a synchronized event contact sheet")
            paths.append(path)
    return paths


def _prompt(
    clip: PreparedDatasetClip, camera_sides: dict[str, int], winner_team: str | None
) -> str:
    source = clip.media.source
    labels = {
        kind: [EVENT_SUBTYPES_V4[index] for index in allowed]
        for kind, allowed in zip(
            EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True
        )
    }
    return f"""Annotate this complete tennis point from the attached synchronized camera sheets.
Each camera's native clip is media/<camera>.mp4. Use ffmpeg to inspect native frames around uncertain
contacts. Every frame on the sheets is labeled with the exact zero-based native frame number.
Valid frames are 0 through {source.num_frames - 1} at {source.fps} fps.
Camera viewpoints on the court's Y axis are {json.dumps(camera_sides)}. When using a player hint,
state the reference camera and report its near or far court end only for shots.
Use the most specific supported subtype: {json.dumps(labels)}.
Exclude practice hits, tosses without contact, and after-point contacts. Use inclusive unlabelable intervals
only where the images do not support a determination. Assign a unique ID to each event and exclusion.
Set in_point for events within the point and service sequence. For each exclusion specify its observed
event kind and whether it occurred within the point before applying the exclusion.
Report the deciding shot ID and terminal event ID when observed. Use unknown with a specific explanation
when the cause cannot be distinguished. For unreturned use serve_ace or rally_untouched. For other
choose a lowercase reason code. Describe visible evidence without names, paths or recording identifiers.
List serve attempts in order (serve 1, then 2 after a fault, repeating the same number after a let with
replay_index starting at 0). Reference a serve event if visible. Use null for missing evidence.
The human score's confirmed winner team is {winner_team or "unavailable"}.
Preserve it if supplied. Estimate its winning court end and report conflict if the visual evidence disagrees.
"""


def annotate_events(
    layout: MatchLayout,
    clip: PreparedDatasetClip,
    workspace: Path,
    *,
    binary: str,
    worker: WorkerDecision,
    camera_sides: dict[str, int],
    winner_team: str | None,
) -> StageResult:
    name = clip.inputs.record.clip_name
    output = layout.ball_events_json(name)
    receipt = workspace / f"{name}.json"
    if not receipt.is_file():
        if output.exists():
            raise ValueError(f"{name}: unexpected existing event annotations")
        with TemporaryDirectory(prefix=".event-", dir=workspace) as staging:
            root = Path(staging)
            work = root / "work"
            media = work / "media"
            media.mkdir(parents=True)
            for video in clip.media.source.videos:
                shutil.copyfile(video.path, media / video.path.name)
            images = contact_sheets(clip, work)
            schema, result, log = (
                root / "schema.json",
                root / "response.json",
                root / "events.jsonl",
            )
            write_json_atomic(schema, _schema())
            home = private_home(
                root, Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
            )
            env = dict(os.environ, CODEX_HOME=str(home), CUDA_VISIBLE_DEVICES="")
            env.pop("CODEX_THREAD_ID", None)
            command = [
                *codex_exec(
                    binary, model=worker.agent_model, effort=worker.agent_effort
                ),
                "-s",
                "workspace-write",
                "-C",
                str(work),
                "--skip-git-repo-check",
                "--color",
                "never",
                "--json",
                "--output-schema",
                str(schema),
                "-o",
                str(result),
            ]
            for image in images:
                command.extend(("-i", str(image)))
            start = monotonic()
            with log.open("w") as stream:
                run = subprocess.run(
                    [*command, "-"],
                    env=env,
                    input=_prompt(clip, camera_sides, winner_team),
                    text=True,
                    stdout=stream,
                    stderr=subprocess.DEVNULL,
                    timeout=1800,
                    check=False,
                )
            status, reason = exit_status(
                "running", None, run.returncode, event_summary(log)
            )
            if status != "succeeded":
                raise RuntimeError(f"Codex event annotation {status}: {reason}")
            turns = [json.loads(line) for line in log.read_text().splitlines()]
            usage = [
                turn["usage"] for turn in turns if turn["type"] == "turn.completed"
            ]
            if len(usage) != 1:
                raise ValueError(
                    "Codex did not report exactly one event annotation usage record"
                )
            parsed = Usage.model_validate(
                {
                    key: value
                    for key, value in usage[0].items()
                    if key in Usage.model_fields
                }
            )
            estimate = EventEstimate.model_validate_json(result.read_text())
            annotation = make_annotation(
                estimate, clip, model=worker.agent_model, winner_team=winner_team
            )
            write_json_atomic(
                receipt,
                {
                    "estimate": estimate.model_dump(mode="json"),
                    "details": {
                        "model": worker.agent_model,
                        "effort": worker.agent_effort,
                        "seconds": round(monotonic() - start, 3),
                        "usage": parsed.model_dump(),
                        "events": dict(
                            Counter(event.subtype for event in annotation.events)
                        ),
                    },
                },
            )
    data = json.loads(receipt.read_text())
    annotation = make_annotation(
        EventEstimate.model_validate(data["estimate"]),
        clip,
        model=worker.agent_model,
        winner_team=winner_team,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if (
        output.exists()
        and BallEventAnnotation.model_validate_json(output.read_bytes()) != annotation
    ):
        raise ValueError(
            f"{name}: saved event annotation differs from the completed Codex result"
        )
    if not output.exists():
        write_json_atomic(output, annotation.model_dump(mode="json"))
    return StageResult((output, receipt), data["details"])
