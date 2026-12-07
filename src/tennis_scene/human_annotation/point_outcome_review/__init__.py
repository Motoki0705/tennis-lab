"""Make a local point review page and synchronized four-camera review videos."""

from __future__ import annotations

import json
import subprocess
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, get_args

from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.ground_truth import UNRETURNED_DETAILS
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcomes import (
    outcome_annotation_sha256,
    read_match_point_outcomes,
    review_input_sha256,
    verify_outcome_media,
)

_TEMPLATE = files("src.tennis_scene.human_annotation.web").joinpath("static", "point_outcome.html")
_CONTACTS = ("shot", "bounce", "net", "unknown")


def _review_video(clip: ClipManifest, layout: MatchLayout, start: int, stop: int, dst: Path) -> None:
    camera_ids = clip.camera_ids
    filters = [
        f"[{i}:v]trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS,"
        f"scale=480:270,setsar=1[v{i}]"
        for i in range(len(camera_ids))
    ]
    slots = ["0_0", "480_0", "0_270", "480_270"]
    views = "".join(f"[v{i}]" for i in range(len(camera_ids)))
    if len(camera_ids) == 1:
        graph = filters[0].replace("[v0]", "[review]")
    else:
        graph = ";".join([
            *filters,
            views + f"xstack=inputs={len(camera_ids)}:layout=" + "|".join(slots[:len(camera_ids)]) + "[review]",
        ])
    args = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "1"]
    for camera in camera_ids:
        source = layout.clip_video(clip.clip_name, camera)
        layout.relative(source)
        args += ["-threads", "1", "-i", str(source)]
    subprocess.run([
        *args, "-filter_complex", graph, "-map", "[review]", "-an", "-threads", "2",
        "-pix_fmt", "yuv420p", "-preset", "fast", "-movflags", "+faststart",
        str(dst),
    ], check=True)


def build_review(layout: MatchLayout, output: Path, names: tuple[str, ...] = ()) -> Path:
    if output.exists() or output.resolve().is_relative_to(layout.root.resolve()):
        raise ValueError("Choose a new review output directory outside the match")
    outcome = read_match_point_outcomes(layout)
    selected = names or layout.clip_names()
    if len(set(selected)) != len(selected) or not set(selected) <= set(layout.clip_names()):
        raise ValueError("Review selection must contain distinct registered clips")
    rows: list[dict[str, Any]] = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".point-review-") as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        for name in selected:
            clip = ClipManifest.load(layout.clip_dir(name))
            if len(clip.camera_ids) > 4:
                raise ValueError("A review video can show up to four cameras")
            point = outcome.points[clip.clip_id]
            annotation = outcome.annotations[clip.clip_id]
            if (annotation.fps, annotation.num_frames, set(annotation.media_sha256)) != (
                clip.fps, clip.num_frames, set(clip.camera_ids),
            ):
                raise ValueError(f"Point estimates disagree with the clip grid: {name}")
            verify_outcome_media(layout, annotation)
            contacts = [
                {"id": (event.model_extra or {}).get("source_event_id", event.id),
                 "kind": event.kind, "subtype": event.subtype, "frame": event.frame}
                for event in annotation.events if event.kind in _CONTACTS
            ]
            anchors = set(point["evidence"]["frames"]) | set(outcome.drafts[clip.clip_id]["evidence"]["frames"])
            for contact in contacts:
                if contact["id"] in (point["terminal_event_id"], point["deciding_contact_event_id"]):
                    anchors.add(contact["frame"])
            start = max(0, min(anchors, default=0) - round(2 * clip.fps))
            stop = min(clip.num_frames, max(anchors, default=clip.num_frames - 1) + 1 + round(2 * clip.fps))
            _review_video(clip, layout, start, stop, stage / f"{name}.mp4")
            rows.append({
                "name": name, "fps": clip.fps, "start": start, "stop": stop,
                "camera_ids": clip.camera_ids, "point": point, "draft": outcome.drafts[clip.clip_id],
                "input_sha256": review_input_sha256(point, outcome_annotation_sha256(annotation)),
                "contacts": contacts,
            })
        payload = json.dumps(
            {"review": outcome.review.model_dump(mode="json"), "causes": get_args(TerminalCause),
             "unreturned_details": UNRETURNED_DETAILS, "rows": rows},
            ensure_ascii=False, allow_nan=False,
        ).replace("<", "\\u003c")
        template = _TEMPLATE.read_text(encoding="utf8")
        (stage / "index.html").write_text(template.replace("__POINT_REVIEW__", payload), encoding="utf8")
        stage.rename(output)
    return output / "index.html"
