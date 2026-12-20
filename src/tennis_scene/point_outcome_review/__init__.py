"""Prepare the point review page and synchronized multi-camera review videos."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any, get_args

from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    UNRETURNED_DETAILS,
    ClipTimeline,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcomes import (
    MatchPointOutcomes,
    outcome_annotation_sha256,
    review_input_sha256,
    verify_outcome_media,
)

from .labels import explain_rationale, page_labels

_PACKAGE = files("src.tennis_scene.point_outcome_review")
_TEMPLATE = _PACKAGE.joinpath("point_outcome.html")
PAGE_SCRIPT = "point_outcome.mjs"
_CONTACTS = ("shot", "bounce", "net", "unknown")
# Each camera keeps this size in the stacked review video. The page draws the
# chosen camera large from the same decoded frame, so all views stay in step.
REVIEW_TILE = (1280, 720)
# A key frame every half second keeps frame stepping and loop restarts quick.
REVIEW_KEYFRAME_INTERVAL = 30
# Opening a clip loops from shortly before the deciding shot to after the end.
FOCUS_LEAD_S = 0.5
FOCUS_TAIL_S = 1.0


def page_script() -> str:
    return _PACKAGE.joinpath(PAGE_SCRIPT).read_text(encoding="utf8")


def review_tiles(
    camera_ids: Sequence[str],
) -> tuple[tuple[int, int], dict[str, tuple[int, int, int, int]]]:
    """Return the stacked frame size and each camera's ``(x, y, width, height)``."""
    if not camera_ids or len(set(camera_ids)) != len(camera_ids):
        raise ValueError("A review video needs distinct cameras")
    width, height = REVIEW_TILE
    columns = 1 if len(camera_ids) == 1 else 2 if len(camera_ids) <= 4 else 3
    rows = -(-len(camera_ids) // columns)
    tiles = {
        camera: (index % columns * width, index // columns * height, width, height)
        for index, camera in enumerate(camera_ids)
    }
    return (columns * width, rows * height), tiles


def _review_video(clip: ClipManifest, layout: MatchLayout, start: int, stop: int, dst: Path) -> None:
    camera_ids = clip.camera_ids
    _, tiles = review_tiles(camera_ids)
    width, height = REVIEW_TILE
    filters = [
        f"[{i}:v]trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS,"
        f"scale={width}:{height},setsar=1[v{i}]"
        for i in range(len(camera_ids))
    ]
    slots = [f"{tiles[camera][0]}_{tiles[camera][1]}" for camera in camera_ids]
    views = "".join(f"[v{i}]" for i in range(len(camera_ids)))
    if len(camera_ids) == 1:
        graph = filters[0].replace("[v0]", "[review]")
    else:
        graph = ";".join([
            *filters,
            views + f"xstack=inputs={len(camera_ids)}:fill=black:layout="
            + "|".join(slots) + "[review]",
        ])
    args = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "1"]
    for camera in camera_ids:
        source = layout.clip_video(clip.clip_name, camera)
        layout.relative(source)
        args += ["-threads", "1", "-i", str(source)]
    subprocess.run([
        *args, "-filter_complex", graph, "-map", "[review]", "-an", "-threads", "2",
        "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20",
        "-g", str(REVIEW_KEYFRAME_INTERVAL), "-movflags", "+faststart",
        str(dst),
    ], check=True)


def side_by_team(point: Mapping[str, Any]) -> dict[str, int] | None:
    """Which court side each pair stands on, from the confirmed winner's side.

    ``None`` means the point does not tell which pair is on which side.
    """
    side, team = point["winner_side"], point["winner_team"]
    if side is None or team is None:
        return None
    if type(side) is not int or side not in (-1, 1) or team not in ("A", "B"):
        raise ValueError(f"Invalid winner side or team: {side!r}, {team!r}")
    return {team: side, "B" if team == "A" else "A": -side}


def focus_range(
    point: Mapping[str, Any], frames: Mapping[str, int], fps: float, start: int, stop: int,
) -> dict[str, Any]:
    """Frames ``[start, stop)`` that the page loops first, and what bounds them."""
    contact = point["deciding_contact_event_id"]
    decision = None if contact is None else frames.get(contact)
    end = point["terminal_frame"]
    if decision is None and end is None:
        return {"start": start, "stop": stop, "basis": "clip"}
    first = min(f for f in (decision, end) if f is not None)
    last = max(f for f in (decision, end) if f is not None)
    basis = "decision" if end is None else "end" if decision is None else "decision_to_end"
    return {
        "start": max(start, first - round(FOCUS_LEAD_S * fps)),
        "stop": min(stop, last + 1 + round(FOCUS_TAIL_S * fps)),
        "basis": basis,
    }


def main_camera(point: Mapping[str, Any], camera_ids: Sequence[str]) -> dict[str, Any]:
    """The camera the AI cites first, or the reason the page cannot show it."""
    cameras = point["evidence"]["cameras"]
    if not cameras:
        return {"camera": camera_ids[0], "cited": None, "issue": "no_evidence_camera"}
    if cameras[0] not in camera_ids:
        return {"camera": camera_ids[0], "cited": cameras[0], "issue": "evidence_camera_missing"}
    return {"camera": cameras[0], "cited": cameras[0], "issue": None}


def _contacts(annotation: Any, timeline: ClipTimeline) -> list[dict[str, Any]]:
    clip_id = annotation.clip_id
    events = [event for event in annotation.events if event.kind in _CONTACTS]
    ingested = {event.source_event_id: event for event in timeline.adopted_events}
    own = {
        (event.model_extra or {}).get("source_event_id", event.id): event for event in events
    }
    if len(own) != len(events) or {
        key: (event.frame, event.kind, event.subtype) for key, event in own.items()
    } != {
        key: (event.frame, event.kind, event.subtype) for key, event in ingested.items()
    }:
        raise ValueError(f"Point estimates and ingested contacts differ: {clip_id}")
    rows = []
    for key, event in own.items():
        side = ingested[key].court_side
        if side not in (None, 0, -1, 1):
            raise ValueError(f"Invalid court side for {clip_id}/{key}: {side!r}")
        rows.append({
            "id": key, "kind": event.kind, "subtype": event.subtype, "frame": event.frame,
            "side": side or None, "in_point": ingested[key].in_point,
        })
    return rows


def prepare_review(
    layout: MatchLayout,
    outcome: MatchPointOutcomes,
    directory: Path,
    names: tuple[str, ...],
    timelines: Mapping[str, ClipTimeline],
) -> str:
    rows: list[dict[str, Any]] = []
    for name in names:
        clip = ClipManifest.load(layout.clip_dir(name))
        point = outcome.points[clip.clip_id]
        annotation = outcome.annotations[clip.clip_id]
        if (annotation.fps, annotation.num_frames, set(annotation.media_sha256)) != (
            clip.fps, clip.num_frames, set(clip.camera_ids),
        ):
            raise ValueError(f"Point estimates disagree with the clip grid: {name}")
        verify_outcome_media(layout, annotation)
        contacts = _contacts(annotation, timelines[clip.clip_id])
        anchors = set(point["evidence"]["frames"]) | set(outcome.drafts[clip.clip_id]["evidence"]["frames"])
        for contact in contacts:
            if contact["id"] in (point["terminal_event_id"], point["deciding_contact_event_id"]):
                anchors.add(contact["frame"])
        start = max(0, min(anchors, default=0) - round(2 * clip.fps))
        stop = min(clip.num_frames, max(anchors, default=clip.num_frames - 1) + 1 + round(2 * clip.fps))
        _review_video(clip, layout, start, stop, directory / f"{name}.mp4")
        (width, height), tiles = review_tiles(clip.camera_ids)
        frames = {contact["id"]: contact["frame"] for contact in contacts}
        rows.append({
            "name": name, "fps": clip.fps, "start": start, "stop": stop,
            "num_frames": clip.num_frames,
            "camera_ids": clip.camera_ids, "point": point, "draft": outcome.drafts[clip.clip_id],
            "input_sha256": review_input_sha256(point, outcome_annotation_sha256(annotation)),
            "contacts": contacts,
            "side_by_team": side_by_team(point),
            "rationale": explain_rationale(point["rationale"], clip.fps),
            "main_camera": main_camera(point, clip.camera_ids),
            "video": {"width": width, "height": height, "tiles": tiles},
            "focus": focus_range(point, frames, clip.fps, start, stop),
        })
    rounds = outcome.review.rounds
    payload = json.dumps(
        {
            "latest_review_date": rounds[-1].date.isoformat() if rounds else None,
            "causes": get_args(TerminalCause),
            "unreturned_details": UNRETURNED_DETAILS,
            "labels": page_labels(),
            "rows": rows,
        },
        ensure_ascii=False, allow_nan=False,
    ).replace("<", "\\u003c")
    template = _TEMPLATE.read_text(encoding="utf8")
    return template.replace("__POINT_REVIEW__", payload)
