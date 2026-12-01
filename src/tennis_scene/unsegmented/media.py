"""CPU export of fixed chunks or detector-derived windows from synchronized media."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any

from src.tennis_scene.clip_studio.export import (
    ClipExportPlan,
    ExportSettings,
    export_clip,
    plan_clip_export,
    verify_existing_export,
)
from src.tennis_scene.clip_studio.project import Clip, ClipSource, ClipStudioProject
from src.tennis_scene.clip_studio.timeline import ExportFrameGrid
from src.tennis_scene.generate_dataset.manifest import (
    CLIP_MANIFEST_FILENAME,
    DATASET_MANIFEST_FILENAME,
    load_dataset_manifest,
    register_exported_clip,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.video_artifact import store_lock
from src.tennis_scene.unsegmented.windows import Window
from src.utils.checksum import dual_sha256
from src.utils.data.verification import FileVersion, file_version
from src.utils.io import load_json, write_json_atomic
from src.utils.video import probe_video_info

if TYPE_CHECKING:
    from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip

MEDIA_BINDING = "unsegmented-media.json"
_MEDIA_SCHEMA = "unsegmented_media_v1"
WINDOW_REPORT_SCHEMA = "unsegmented_windows_v2"


def media_inputs_digest(
    index_sha256: str, binding_sha256: str, clips: Sequence[PreparedDatasetClip]
) -> str:
    digest: str = document_digest(
        {
            "index_sha256": index_sha256,
            "binding_sha256": binding_sha256,
            "clips": {
                clip.inputs.record.clip_id: {
                    "manifest": clip.inputs.manifest_sha256,
                    "media": dict(clip.inputs.media_sha256),
                }
                for clip in clips
            },
        }
    )
    return digest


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
    job: tuple[ClipExportPlan, ExportSettings, dict[Path, FileVersion]],
) -> tuple[Path, float, int, bool]:
    plan, settings, source_versions = job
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
        _check_source_versions(source_versions)
        size = sum(path.stat().st_size for path in result.video_paths)
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.clip_dir.rename(destination)
    return destination / CLIP_MANIFEST_FILENAME, perf_counter() - began, size, False


def _check_source_versions(versions: Mapping[Path, FileVersion]) -> None:
    for path, version in versions.items():
        if file_version(path) != version:
            raise ValueError(f"Source video changed during media export: {path}")


def read_media_binding(
    dataset: Path, dataset_id: str, video_id: str, kind: str
) -> tuple[dict[str, Any], str]:
    path = dataset / MEDIA_BINDING
    if not path.is_file():
        raise ValueError("Media is missing its source binding; export a new version")
    pin = dual_sha256(path)
    binding: dict[str, Any] = load_json(path)
    if (
        binding.get("schema") != _MEDIA_SCHEMA
        or binding.get("dataset_id") != dataset_id
        or binding.get("video_id") != video_id
        or binding.get("kind") != kind
        or dual_sha256(path) != pin
    ):
        raise ValueError("Media binding does not describe this dataset, video and kind")
    return binding, pin


def media_frame_span(
    manifest: Mapping[str, Any], binding: Mapping[str, Any]
) -> tuple[int, int]:
    """Check the stored grid and its projection to every source camera."""
    recording = binding["recording"]
    grid = ExportFrameGrid(binding["frame_origin_sec"], recording["fps"])
    start, end = manifest["global_start_sec"], manifest["global_end_sec"]
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError(f"{manifest['clip_id']}: invalid media time range")
    first, stop = grid.frame(start), grid.frame(end)
    if (
        manifest["fps"] != grid.fps
        or first < 0
        or stop <= first
        or stop - first != manifest["num_frames"]
        or abs(grid.time(first) - start) > 1e-8
        or abs(grid.time(stop) - end) > 1e-8
    ):
        raise ValueError(f"{manifest['clip_id']}: media is off the shared frame grid")
    cameras = recording["cameras"]
    if [c["camera_id"] for c in cameras] != manifest["camera_ids"]:
        raise ValueError(
            f"{manifest['clip_id']}: media camera order differs from source"
        )
    for source, camera in zip(cameras, manifest["cameras"], strict=True):
        offset, fps = source["offset_sec"], source["source_fps"]
        expected = (
            grid.source_frame(first, offset, fps),
            grid.source_frame(stop - 1, offset, fps),
        )
        if (
            camera["camera_id"] != source["camera_id"]
            or camera["offset_sec"] != offset
            or camera["source_fps"] != fps
            or expected != (camera["source_frame_start"], camera["source_frame_end"])
        ):
            raise ValueError(
                f"{manifest['clip_id']}/{source['camera_id']}: source frames disagree with the shared grid"
            )
    return first, stop


def chunk_frame_spans(
    manifests: Sequence[Mapping[str, Any]], binding: Mapping[str, Any]
) -> dict[str, tuple[int, int]]:
    spans = {}
    previous_stop = 0
    for manifest in sorted(manifests, key=lambda row: row["global_start_sec"]):
        clip_id = manifest["clip_id"]
        first, stop = media_frame_span(manifest, binding)
        if first != previous_stop:
            raise ValueError(f"{clip_id}: gap or overlap between chunk frame spans")
        spans[clip_id] = first, stop
        previous_stop = stop
    return spans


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
    window_report: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    if not ranges or type(workers) is not int or workers < 1:
        raise ValueError("Export requires at least one range and one worker")
    if any(a.end_sec > b.start_sec for a, b in zip(ranges, ranges[1:], strict=False)):
        raise ValueError("Export ranges must be ordered and disjoint")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Export FPS must be finite and positive")
    output = output.resolve()
    settings = ExportSettings(output, fps, None, None, crf, False)
    versions = {source.path: file_version(source.path) for source in sources}
    infos = [probe_video_info(source.path) for source in sources]
    recording = {
        "fps": fps,
        "crf": crf,
        "cameras": [
            {
                "camera_id": source.camera_id,
                "sha256": dual_sha256(source.path),
                "offset_sec": source.offset_sec,
                "source_fps": info.fps,
            }
            for source, info in zip(sources, infos, strict=True)
        ],
    }
    _check_source_versions(versions)
    if prefix == "chunk" and window_report is None:
        origin = ranges[0].start_sec
    elif prefix == "window" and window_report is not None:
        if (
            window_report.get("schema") != WINDOW_REPORT_SCHEMA
            or window_report.get("video_id") != video_id
            or window_report.get("dataset_id") != dataset_id
            or window_report.get("recording") != recording
        ):
            raise ValueError(
                "Window report pins different source media, synchronization or export settings"
            )
        origin = window_report["frame_origin_sec"]
    else:
        raise ValueError("Window exports require a pinned window report")
    if not math.isfinite(origin) or origin > ranges[0].start_sec:
        raise ValueError("The media frame origin must precede all cuts")
    binding = {
        "schema": _MEDIA_SCHEMA,
        "kind": prefix,
        "dataset_id": dataset_id,
        "video_id": video_id,
        "frame_origin_sec": origin,
        "recording": recording,
    }
    clips = [
        Clip(f"{prefix}_{round(w.start_sec * 1000):07d}", w.start_sec, w.end_sec)
        for w in ranges
    ]
    project = ClipStudioProject(
        dataset_id=dataset_id, video_id=video_id, sources=list(sources), clips=clips
    )
    plans = [
        plan_clip_export(project, infos, clip, settings, frame_origin_sec=origin)
        for clip in clips
    ]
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
                MEDIA_BINDING,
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
        binding_path = output / MEDIA_BINDING
        if binding_path.is_file():
            if load_json(binding_path) != binding:
                raise ValueError(
                    "Existing media pins different sources, synchronization or export settings"
                )
        elif present or (output / DATASET_MANIFEST_FILENAME).exists():
            raise ValueError(
                "Existing media is missing its source binding; export a new version"
            )
        else:
            write_json_atomic(binding_path, binding)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            encoded = pool.map(_encode, [(plan, settings, versions) for plan in plans])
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
        _check_source_versions(versions)
    return {
        "dataset_id": dataset_id,
        "video_id": video_id,
        "fps": fps,
        "crf": crf,
        "workers": workers,
        "wall_seconds": perf_counter() - began,
        "clips": rows,
    }
