"""CPU export of fixed chunks or detector-derived windows from synchronized media."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.tennis_scene.clip_studio.export import (
    ClipExportPlan,
    ExportSettings,
    export_clip,
    plan_clip_export,
    verify_existing_export,
)
from src.tennis_scene.clip_studio.project import Clip, ClipSource, ClipStudioProject
from src.tennis_scene.generate_dataset.manifest import (
    CLIP_MANIFEST_FILENAME,
    DATASET_MANIFEST_FILENAME,
    load_dataset_manifest,
    register_exported_clip,
)
from src.tennis_scene.pipeline.provenance.video_artifact import store_lock
from src.tennis_scene.unsegmented.windows import Window
from src.utils.video import probe_video_info


def chunk_windows(start: float, end: float, duration: float) -> list[Window]:
    if (
        not all(map(math.isfinite, (start, end, duration)))
        or start >= end
        or duration <= 0
    ):
        raise ValueError("A chunk range needs finite bounds and a positive duration")
    return [
        Window(start + i * duration, min(end, start + (i + 1) * duration))
        for i in range(math.ceil((end - start) / duration - 1e-9))
    ]


def _encode(
    job: tuple[ClipExportPlan, ExportSettings],
) -> tuple[Path, float, int, bool]:
    plan, settings = job
    began = perf_counter()
    root = settings.output_dir
    destination = root / "videos" / plan.video_id / "clips" / plan.clip_name
    if verify_existing_export(plan, settings):
        size = sum(
            (destination / "media" / f"{cam.camera_id}.mp4").stat().st_size
            for cam in plan.cameras
        )
        return destination / CLIP_MANIFEST_FILENAME, perf_counter() - began, size, True

    # Encode into a private dataset. The destination only ever sees a complete clip.
    with TemporaryDirectory(dir=root, prefix=".encoding-") as directory:
        result = export_clip(plan, replace(settings, output_dir=Path(directory)))
        size = sum(path.stat().st_size for path in result.video_paths)
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.clip_dir.rename(destination)
    return destination / CLIP_MANIFEST_FILENAME, perf_counter() - began, size, False


def export_windows(
    sources: Sequence[ClipSource],
    ranges: Sequence[Window],
    *,
    dataset_id: str,
    video_id: str,
    prefix: str,
    output: Path,
    fps: float,
    crf: int,
    workers: int,
) -> dict[str, object]:
    if not ranges or type(workers) is not int or workers < 1:
        raise ValueError("Export requires at least one range and one worker")
    if any(a.end_sec > b.start_sec for a, b in zip(ranges, ranges[1:], strict=False)):
        raise ValueError("Export ranges must be ordered and disjoint")
    output = output.resolve()
    settings = ExportSettings(output, fps, None, None, crf, False)
    infos = [probe_video_info(source.path) for source in sources]
    clips = [
        Clip(f"{prefix}_{round(w.start_sec * 1000):07d}", w.start_sec, w.end_sec)
        for w in ranges
    ]
    project = ClipStudioProject(
        dataset_id=dataset_id, video_id=video_id, sources=list(sources), clips=clips
    )
    plans = [plan_clip_export(project, infos, clip, settings) for clip in clips]
    wanted = {f"{video_id}/{p.clip_name}" for p in plans}
    if len(wanted) != len(plans):
        raise ValueError("Clips share the same export name")

    began = perf_counter()
    rows = []
    with store_lock(output, ".unsegmented-export.lock"):
        inventory = output / "videos"
        for child in output.iterdir():
            if child.name not in {
                "videos",
                DATASET_MANIFEST_FILENAME,
                ".unsegmented-export.lock",
            } and not child.name.startswith(".encoding-"):
                raise ValueError(f"Output is not an unsegmented media dataset: {child}")
        present = {
            directory.relative_to(inventory).as_posix().replace("/clips/", "/", 1)
            for directory in inventory.glob("*/clips/*")
        }
        if present - wanted:
            raise ValueError("Output contains clips outside the requested inventory")
        if (output / DATASET_MANIFEST_FILENAME).is_file():
            dataset = load_dataset_manifest(output)
            if dataset.dataset_id != dataset_id or set(dataset.clips) - wanted:
                raise ValueError(
                    "Output dataset index differs from the requested inventory"
                )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            encoded = pool.map(_encode, [(plan, settings) for plan in plans])
            for plan, (manifest, seconds, size, reused) in zip(
                plans, encoded, strict=True
            ):
                # Only the coordinator updates the common index. Each worker can
                # process multiple clips without acquiring a nested registry lock.
                register_exported_clip(output, manifest)
                rows.append(
                    {
                        "clip_id": f"{video_id}/{plan.clip_name}",
                        "global_start_sec": plan.global_start_sec,
                        "global_end_sec": plan.global_end_sec,
                        "num_frames": plan.num_frames,
                        "seconds": seconds,
                        "media_bytes": size,
                        "reused": reused,
                    }
                )
    return {
        "dataset_id": dataset_id,
        "video_id": video_id,
        "fps": fps,
        "crf": crf,
        "workers": workers,
        "wall_seconds": perf_counter() - began,
        "clips": rows,
    }
