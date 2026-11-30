"""Export synchronized chunks or ball windows of the unsegmented Meiji video.

Fixed-length chunks feed the ball stage; ``--windows`` exports the windows of a
``ball_windows.py`` report as the stage 2 clips. Both use the Clip Studio
exporter on the four raw camera files. Camera
offsets come from the existing dataset clip manifests, which carry the one
audio-sync offset per camera; the script stops unless every clip agrees.
No point annotation or ``projects.json`` is read.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.tennis_scene.clip_studio import export
from src.tennis_scene.clip_studio.project import Clip, ClipSource, ClipStudioProject
from src.utils.io import load_json, write_json_atomic
from src.utils.video import probe_video_info

DATASET_ID = "meiji_4cam"
VIDEO = "video_000"
CAMERAS = ("cam0", "cam1", "cam2", "cam3")
FPS = 60000 / 1001
CRF = 17


def sync_offsets(dataset: Path, raw: Path) -> dict[str, float]:
    """Return the per-camera offset shared by every clip of the video."""
    seen: dict[str, set[float]] = {camera: set() for camera in CAMERAS}
    clips = sorted((dataset / "videos" / VIDEO / "clips").glob("*/clip.json"))
    if not clips:
        raise ValueError(f"No clip manifests below {dataset}")
    for path in clips:
        manifest = json.loads(path.read_text())
        if manifest["camera_ids"] != list(CAMERAS):
            raise ValueError(f"{path}: unexpected camera axis")
        for camera in manifest["cameras"]:
            if Path(camera["source_path"]).name != f"{camera['camera_id']}.mp4":
                raise ValueError(f"{path}: unexpected source file")
            seen[camera["camera_id"]].add(float(camera["offset_sec"]))
    if any(len(values) != 1 for values in seen.values()):
        raise ValueError(f"Camera offsets differ between clips: {seen}")
    for camera in CAMERAS:
        if not (raw / f"{camera}.mp4").is_file():
            raise ValueError(f"Missing raw video {raw / camera}.mp4")
    return {camera: next(iter(values)) for camera, values in seen.items()}


def window_clips(report: Path) -> list[Clip]:
    items = sorted(load_json(report)["windows"], key=lambda w: w["start_sec"])
    return [
        Clip(f"window_{round(w['start_sec'] * 1000):07d}", w["start_sec"], w["end_sec"])
        for w in items
    ]


def chunk_clips(start: float, end: float, seconds: float) -> list[Clip]:
    count = math.ceil((end - start) / seconds - 1e-9)
    clips = []
    for index in range(count):
        left = start + index * seconds
        right = min(end, left + seconds)
        clips.append(Clip(f"chunk_{round(left * 1000):07d}", left, right))
    return clips


# The exporter's own registration, captured once so that the lock below always
# wraps it and never itself (a nested flock on a second descriptor of the same
# file would block its own process).
_REGISTER = export.register_exported_clip


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _install_registry_lock(output: str) -> None:
    """Serialize the dataset.json rewrite of each clip across worker processes."""
    lock = Path(output) / ".dataset.lock"

    def locked_register(*args: Any, **kwargs: Any) -> Any:
        with _locked(lock):
            return _REGISTER(*args, **kwargs)

    export.register_exported_clip = locked_register


def _export_one(job: dict[str, Any]) -> dict[str, Any]:
    output = Path(job["output"])
    project = ClipStudioProject(
        dataset_id=DATASET_ID,
        video_id=VIDEO,
        sources=[
            ClipSource(Path(path), camera, offset)
            for camera, path, offset in job["sources"]
        ],
        clips=[Clip(job["name"], job["start"], job["end"])],
    )
    settings = export.ExportSettings(output, FPS, None, None, CRF, False)
    infos = [probe_video_info(source.path) for source in project.sources]
    began = time.perf_counter()
    plan = export.plan_clip_export(project, infos, project.clips[0], settings)
    result = export.export_clip(plan, settings)
    return {
        "clip_id": f"{VIDEO}/{job['name']}",
        "global_start_sec": job["start"],
        "global_end_sec": job["end"],
        "num_frames": plan.num_frames,
        "seconds": time.perf_counter() - began,
        "media_bytes": sum(path.stat().st_size for path in result.video_paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--sync-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--chunk-seconds", type=float, default=60.0)
    parser.add_argument(
        "--windows",
        type=Path,
        help="ball_windows.py report to export instead of chunks.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not all(p.is_absolute() for p in (args.raw, args.sync_dataset, args.output)):
        parser.error("Provide absolute raw, sync dataset and output paths.")
    offsets = sync_offsets(args.sync_dataset, args.raw)
    infos = {camera: probe_video_info(args.raw / f"{camera}.mp4") for camera in CAMERAS}
    covered = (
        max(-offsets[c] for c in CAMERAS),
        min(infos[c].frame_count / infos[c].fps - offsets[c] for c in CAMERAS),
    )
    if (args.windows is None) == (args.start is None or args.end is None):
        parser.error("Give either --start/--end or --windows.")
    clips = (
        window_clips(args.windows)
        if args.windows is not None
        else chunk_clips(args.start, args.end, args.chunk_seconds)
    )
    if not all(covered[0] <= c.start_sec < c.end_sec <= covered[1] for c in clips):
        raise ValueError(f"Clips must lie in the common coverage {covered}")
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [(c, str(args.raw / f"{c}.mp4"), offsets[c]) for c in CAMERAS]
    jobs = [
        {
            "output": str(args.output),
            "sources": sources,
            "name": clip.name,
            "start": clip.start_sec,
            "end": clip.end_sec,
        }
        for clip in clips
    ]
    began = time.perf_counter()
    with ProcessPoolExecutor(
        args.workers,
        initializer=_install_registry_lock,
        initargs=(str(args.output),),
    ) as pool:
        chunks = list(pool.map(_export_one, jobs))
    write_json_atomic(
        args.report,
        {
            "dataset_id": DATASET_ID,
            "video_id": VIDEO,
            "offsets_sec": offsets,
            "raw_frames": {c: infos[c].frame_count for c in CAMERAS},
            "raw_fps": {c: infos[c].fps for c in CAMERAS},
            "common_coverage_sec": list(covered),
            "fps": FPS,
            "crf": CRF,
            "workers": args.workers,
            "wall_seconds": time.perf_counter() - began,
            "chunks": chunks,
        },
    )


if __name__ == "__main__":
    main()
