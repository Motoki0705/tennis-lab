"""Make a local point review page and synchronized four-camera review videos."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, get_args

from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcomes import point_sha256, read_match_point_outcomes
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

_STATIC = Path(__file__).parent / "web/static"
_CONTACTS = ("shot", "bounce", "net", "unknown")
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.point_outcome_review",
    fields=(
        BoundaryPathField("match_directory", PathRole.DATA, PathDirection.INPUT, PathKind.DIRECTORY, must_exist=True, allow_role_root=True),
        BoundaryPathField("output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY),
    ),
)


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
                "input_sha256": point_sha256(point), "contacts": contacts,
            })
        payload = json.dumps(
            {"review": outcome.review.model_dump(mode="json"), "causes": get_args(TerminalCause), "rows": rows},
            ensure_ascii=False, allow_nan=False,
        ).replace("<", "\\u003c")
        template = (_STATIC / "point_outcome.html").read_text(encoding="utf8")
        (stage / "index.html").write_text(template.replace("__POINT_REVIEW__", payload), encoding="utf8")
        stage.rename(output)
    return output / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clip", action="append", default=[])
    args = parser.parse_args()
    match = args.match_directory.expanduser().resolve()
    output = args.output.expanduser().resolve()
    resolver = PathResolver(RuntimePathRoots(
        project_root=PROJECT_ROOT, data_root=match, output_root=output.parent,
        artifact_root=PROJECT_ROOT, checkpoint_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT, external_asset_root=PROJECT_ROOT,
    ))
    paths = PATH_BOUNDARY.validate({"match_directory": match, "output": output}, resolver=resolver)
    print(build_review(
        MatchLayout(paths.declared("match_directory").path), paths.declared("output").path, tuple(args.clip),
    ))


if __name__ == "__main__":
    main()
