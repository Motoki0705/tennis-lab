"""Generate the offline review page and muted, synchronized four-camera videos."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import Any

from build_draft import CAUSES, DETAILS, DRAFT_NAME, OUT_DIR, UNDETERMINED
from gt_inputs import CAMERAS, ROOT, read_inputs

from src.tennis_scene.analytics.ingest.score_adapter import ScoredClip

TEMPLATE = Path(__file__).with_name("review.html")
REVIEW_FPS = "60000/1001"


def render_video(
    path: Path,
    sources: list[tuple[str, Path, float]],
    duration: float,
) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-filter_complex_threads",
        "2",
    ]
    filters = []
    for index, (camera, source, start) in enumerate(sources):
        command.extend(["-threads", "2", "-ss", f"{start:.9f}", "-i", str(source)])
        filters.append(
            f"[{index}:v]setpts=PTS-STARTPTS,fps={REVIEW_FPS},"
            "scale=1280:720:flags=bicubic,setsar=1,"
            f"drawtext=text={camera}:x=14:y=14:fontsize=26:"
            f"fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=7[v{index}]"
        )
    filters.append(
        "[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1[v]"
    )
    staged = path.with_name(f".{path.stem}.partial.mp4")
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[v]",
            "-t",
            f"{duration:.9f}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "17",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(staged),
        ]
    )
    try:
        subprocess.run(command, check=True)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def review_row(clip: ScoredClip, point: dict[str, Any]) -> dict[str, Any]:
    v4 = clip.v4
    fps = v4.clip.fps
    events = [
        {
            "id": event.source_event_id,
            "frame": event.frame,
            "kind": event.kind,
            "type": event.subtype or event.kind,
            "side": event.court_side if event.court_side in (-1, 1) else None,
            "status": event.status,
            "in_point": event.in_point,
        }
        for event in v4.events
    ]
    by_id = {event["id"]: event for event in events}
    contact = by_id.get(point["deciding_contact_event_id"])
    evidence_frames = point["evidence"]["frames"]
    first = min(evidence_frames[0], contact["frame"] if contact else evidence_frames[0])
    last = max(evidence_frames[-1], point["terminal_frame"] or 0)
    # A short lead-in also gives context to unlabelled terminal contacts.
    start = max(first / fps - 0.65, 0.0)
    end = last / fps + 1.5
    clip_name = v4.clip.clip_name
    video_src = f"videos/{clip_name}_{first}_{last}.mp4"
    result = {
        "point": point,
        "split": v4.split,
        "fps": fps,
        "start": start,
        "end": end,
        "video": video_src,
        "events": events,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--clip", action="append", help="encode only these clip names")
    parser.add_argument("--page-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or (args.clip and args.page_only):
        parser.error("use a positive job count and either --clip or --page-only")

    data_root = args.data_root.resolve()
    out = data_root / OUT_DIR
    review_root = out / "review_v1"
    (review_root / "videos").mkdir(parents=True, exist_ok=True)
    raw = (out / DRAFT_NAME).read_bytes()
    digest = sha256(raw).hexdigest()
    draft = json.loads(raw)
    scored = read_inputs(data_root)
    if draft["inputs"] != {
        "v4_manifest_sha256": scored.release.manifest_sha256,
        "projects_sha256": scored.projects_sha256,
    }:
        raise ValueError("Draft refers to different input bytes")
    clips = {clip.v4.clip_id: clip for clip in scored.clips}
    rows = [
        review_row(clips[point["clip_id"]], point)
        for point in draft["points"]
        if point["confidence"] == "low"
    ]
    by_camera = {source["camera_id"]: source for source in scored.sources}

    def encode(row: dict[str, Any]) -> None:
        clip = clips[row["point"]["clip_id"]]
        start = clip.v4.global_start_sec + row["start"]
        sources = [
            (
                camera,
                data_root / str(by_camera[camera]["path"]),
                start + float(by_camera[camera]["offset_sec"]),
            )
            for camera in CAMERAS
        ]
        path = review_root / row["video"]
        render_video(path, sources, row["end"] - row["start"])
        print(path.name, flush=True)

    selected = rows
    if args.clip:
        requested = set(args.clip)
        selected = [
            row for row in rows if row["point"]["clip_id"].split("/")[-1] in requested
        ]
        if len(selected) != len(requested):
            raise ValueError(
                "Requested clip name is outside the low-confidence inventory"
            )
    if not args.page_only:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(encode, selected))
    if args.clip:
        return

    missing = [
        row["video"] for row in rows if not (review_root / row["video"]).is_file()
    ]
    if missing:
        raise ValueError(f"Missing review videos: {missing}")
    payload = {
        "draft_sha256": digest,
        "causes": CAUSES,
        "details": DETAILS,
        "undetermined": UNDETERMINED,
        "rows": rows,
    }
    inline_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = TEMPLATE.read_text(encoding="utf-8").replace("__REVIEW_DATA__", inline_json)
    index = review_root / "index.html"
    staged = index.with_suffix(".html.new")
    staged.write_text(page, encoding="utf-8")
    staged.replace(index)
    print(f"{len(rows)} review rows: {index}")


if __name__ == "__main__":
    main()
