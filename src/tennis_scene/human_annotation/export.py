"""Export synchronized clips that satisfy the tennis_scene pipeline contract.

`TennisSceneOrchestrator` requires per-camera videos with identical fps,
frame count and resolution. The exporter cuts each project clip from the
unsynchronized sources by mapping every output frame's global time to the
nearest source frame (project convention ``local = global + offset_sec``),
re-encodes, and writes a ``clip.json`` manifest whose ``video_paths`` /
``camera_ids`` plug directly into ``run_pipeline.py``.

Planning (:func:`plan_clip_export`) is pure and fully validated; encoding
(:func:`encode_clip`) streams each source once in index order, so long
videos are never decoded beyond the clip's span. All cameras are encoded at
the same time, on the GPU if it has room for that. Exported files are
re-probed and checked against the plan — a broken export raises instead of
producing an out-of-contract clip.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import av
import cv2
import numpy as np

from src.tennis_scene.camera_calibration import CameraCorrection, camera_corrections
from src.tennis_scene.generate_dataset.manifest import CLIP_SCHEMA_VERSION, ClipManifest
from src.tennis_scene.human_annotation.imaging import compute_letterbox, letterbox_frame
from src.tennis_scene.human_annotation.project import Clip, HumanAnnotationProject
from src.tennis_scene.human_annotation.timeline import (
    source_coverage_sec,
    source_frame_index,
)
from src.tennis_scene.match_layout import (
    CLIP_MANIFEST_FILENAME,
    HUMAN_AUTHOR,
    MatchLayout,
    match_lock,
    validate_clip_name,
)
from src.utils.atomic_rename import RENAME_EXCHANGE, renameat2
from src.utils.io import load_json, save_json_atomic, sync_directory, utc_now_iso
from src.utils.video import (
    RandomAccessVideoReader,
    VideoInfo,
    VideoWriter,
    probe_video_info,
)
from src.utils.video.gpu import GpuVideoUnavailable, reserve_gpu_video
from src.utils.video.resample import Resampling, release_unused_gpu_memory
from src.utils.video.transcode import X264, Nvenc, PictureNotPlain, copy_frames

LOGGER = logging.getLogger(__name__)

# The GPU has a scale of its own. With 4 more it is on a par with x264 for the picture as
# a whole (39.8 dB against 40.2 dB at crf 17), and a moving ball or racket stays much
# sharper (38.6 dB against 31.9 dB). The files become twice as large.
CQ_ABOVE_CRF = 4


@dataclass(frozen=True)
class ExportSettings:
    """Target format of exported clips.

    Attributes:
        output_dir: Match root. Clips are written below ``clips/clip_NNN``.
        fps: Target frame rate. ``None`` requires all sources to share one
            fps (which is then used).
        width, height: Target resolution. Both ``None`` requires all sources
            to share one resolution; otherwise both must be set and sources
            are letterboxed into it.
        crf: Quality on the scale of x264 (17 is visually lossless). The GPU
            encodes with the setting that comes closest.
        overwrite: Allow re-exporting into an existing clip directory.
    """

    output_dir: Path
    fps: float | None
    width: int | None
    height: int | None
    crf: int
    overwrite: bool


@dataclass(frozen=True)
class CameraExportPlan:
    """Frame mapping of one camera for one clip."""

    camera_id: str
    source_path: Path
    offset_sec: float
    source_info: VideoInfo
    frame_indices: tuple[int, ...]
    # The lens to remove after the picture was fitted into the clip size.
    correction: CameraCorrection | None = None


@dataclass(frozen=True)
class ClipExportPlan:
    """Validated, self-contained description of one clip export."""

    layout: MatchLayout
    clip_name: str
    global_start_sec: float
    global_end_sec: float
    fps: float
    width: int
    height: int
    num_frames: int
    cameras: tuple[CameraExportPlan, ...]


@dataclass(frozen=True)
class ClipExportResult:
    """Artifacts written for one exported clip."""

    clip_dir: Path
    video_paths: list[Path]
    manifest_path: Path


def _resolve_target_fps(infos: Sequence[VideoInfo], settings: ExportSettings) -> float:
    if settings.fps is not None:
        if settings.fps <= 0:
            raise ValueError(f"fps must be positive, got {settings.fps}")
        return float(settings.fps)
    fps_values = sorted({round(info.fps, 6) for info in infos})
    if len(fps_values) != 1:
        raise ValueError(
            f"sources have mixed fps {fps_values}; set an explicit export fps"
        )
    # Keep the native rational rate when all views agree at the comparison
    # precision. Rounding 60000/1001 changes the written media time base.
    return float(infos[0].fps)


def _resolve_target_size(
    infos: Sequence[VideoInfo], settings: ExportSettings
) -> tuple[int, int]:
    if (settings.width is None) != (settings.height is None):
        raise ValueError("width and height must be set together (or both omitted)")
    if settings.width is not None and settings.height is not None:
        width, height = int(settings.width), int(settings.height)
    else:
        sizes = sorted({(info.width, info.height) for info in infos})
        if len(sizes) != 1:
            raise ValueError(
                f"sources have mixed resolutions {sizes}; "
                "set explicit export width/height"
            )
        width, height = sizes[0]
    if width <= 0 or height <= 0:
        raise ValueError(f"target size must be positive, got {width}x{height}")
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(
            f"target size must be even for H.264 encoding, got {width}x{height}"
        )
    return width, height


def plan_clip_export(
    project: HumanAnnotationProject,
    infos: Sequence[VideoInfo],
    clip: Clip,
    settings: ExportSettings,
) -> ClipExportPlan:
    """Validate and compute the per-camera frame mapping for one clip.

    Raises:
        ValueError: On invalid project/clip, mixed formats without explicit
            targets, or when a camera does not cover the clip's global range.
    """
    errors = project.validate()
    if errors:
        raise ValueError(f"Invalid project: {errors}")
    if len(infos) != len(project.sources):
        raise ValueError(
            f"infos length {len(infos)} must match sources {len(project.sources)}"
        )

    fps = _resolve_target_fps(infos, settings)
    width, height = _resolve_target_size(infos, settings)

    num_frames = round(clip.duration_sec * fps)
    if num_frames < 1:
        raise ValueError(
            f"clip '{clip.name}' spans {clip.duration_sec:.3f}s which is shorter "
            f"than one frame at {fps} fps"
        )

    layout = MatchLayout(settings.output_dir)
    if project.match_id != layout.match_id:
        raise ValueError("Project and export match IDs differ")
    corrections = camera_corrections(
        layout, [source.camera_id for source in project.sources], (width, height)
    ) or (None,) * len(infos)
    cameras: list[CameraExportPlan] = []
    for source, info, correction in zip(
        project.sources, infos, corrections, strict=True
    ):
        indices: list[int] = []
        for output_frame in range(num_frames):
            global_sec = clip.start_sec + output_frame / fps
            index = source_frame_index(
                global_sec,
                offset_sec=source.offset_sec,
                fps=info.fps,
                frame_count=info.frame_count,
            )
            if index is None:
                coverage = source_coverage_sec(
                    offset_sec=source.offset_sec,
                    duration_sec=info.frame_count / info.fps,
                )
                raise ValueError(
                    f"camera '{source.camera_id}' does not cover clip "
                    f"'{clip.name}' at global t={global_sec:.3f}s "
                    f"(coverage [{coverage[0]:.3f}, {coverage[1]:.3f}]s)"
                )
            indices.append(index)
        cameras.append(
            CameraExportPlan(
                camera_id=source.camera_id,
                source_path=source.path,
                offset_sec=source.offset_sec,
                source_info=info,
                frame_indices=tuple(indices),
                correction=correction,
            )
        )
    return ClipExportPlan(
        layout=layout,
        clip_name=validate_clip_name(clip.clip_key),
        global_start_sec=clip.start_sec,
        global_end_sec=clip.end_sec,
        fps=fps,
        width=width,
        height=height,
        num_frames=num_frames,
        cameras=tuple(cameras),
    )


def _is_redrawn(camera: CameraExportPlan, plan: ClipExportPlan) -> bool:
    source = camera.source_info
    fits = (source.width, source.height) == (plan.width, plan.height)
    return camera.correction is not None or not fits


def _resampling(camera: CameraExportPlan, plan: ClipExportPlan) -> Resampling:
    """Fit the pictures into the clip and remove their lens, both in one step."""
    source_size = (camera.source_info.width, camera.source_info.height)
    size = (plan.width, plan.height)
    if camera.correction is not None:
        positions = camera.correction.correction.sampling(size)
    else:
        columns, rows = np.meshgrid(*(np.arange(n, dtype=np.float32) for n in size))
        positions = np.stack([columns, rows], axis=-1).astype(np.float32)
    if source_size != size:
        fit = compute_letterbox(*source_size, *size)
        border = np.array([fit.pad_x, fit.pad_y], np.float32)
        step = np.array(source_size, np.float32) / (fit.scaled_width, fit.scaled_height)
        # The edges of the pictures meet, not the centres of their first pixels.
        positions = ((positions - border + 0.5) * step - 0.5).astype(np.float32)
    return Resampling(positions)


def _write_converted_video(
    camera: CameraExportPlan,
    plan: ClipExportPlan,
    video_path: Path,
    crf: int,
    on_frame: Callable[[], None],
) -> None:
    """Pictures of other formats, and larger ones, go through RGB, on the CPU."""
    table = (
        None
        if camera.correction is None
        else np.ascontiguousarray(
            np.moveaxis(
                camera.correction.correction.sampling((plan.width, plan.height)), -1, 0
            )
        )
    )
    previous_index: int | None = None
    previous_frame: np.ndarray | None = None
    with (
        RandomAccessVideoReader(camera.source_path) as reader,
        VideoWriter(video_path, fps=plan.fps, crf=crf) as writer,
    ):
        for index in camera.frame_indices:
            if index == previous_index and previous_frame is not None:
                frame_rgb = previous_frame
            else:
                frame_bgr = reader.read(index)
                frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
                frame_rgb, _ = letterbox_frame(frame_rgb, plan.width, plan.height)
                if table is not None:
                    x, y = table
                    frame_rgb = np.asarray(
                        cv2.remap(frame_rgb, x, y, cv2.INTER_CUBIC), np.uint8
                    )
                previous_index = index
                previous_frame = frame_rgb
            writer.write_frame(frame_rgb)
            on_frame()


def _write_camera_video(
    camera: CameraExportPlan,
    plan: ClipExportPlan,
    video_path: Path,
    crf: int,
    encoder: X264 | Nvenc,
    on_frame: Callable[[], None],
) -> None:
    source_size = (camera.source_info.width, camera.source_info.height)
    size = (plan.width, plan.height)
    if compute_letterbox(*source_size, *size).scale < 1:
        # A few pixels cannot stand for all those that a smaller picture leaves out.
        LOGGER.info("%s is converted from %s to %s pixels", camera.source_path, source_size, size)
        _write_converted_video(camera, plan, video_path, crf, on_frame)
        return
    try:
        copy_frames(
            camera.source_path,
            camera.frame_indices,
            video_path,
            source_fps=camera.source_info.fps,
            fps=plan.fps,
            encoder=encoder,
            resampling=_resampling(camera, plan) if _is_redrawn(camera, plan) else None,
            on_frame=on_frame,
        )
    except PictureNotPlain as reason:
        LOGGER.info("%s is converted, as %s", camera.source_path, reason)
        _write_converted_video(camera, plan, video_path, crf, on_frame)


def build_clip_manifest(plan: ClipExportPlan) -> dict[str, Any]:
    """Describe a pure export plan, also used for read-only project comparison."""
    cameras: list[dict[str, Any]] = []
    for camera in plan.cameras:
        source_size = (camera.source_info.width, camera.source_info.height)
        letterbox = (
            compute_letterbox(*source_size, plan.width, plan.height).to_dict()
            if source_size != (plan.width, plan.height)
            else None
        )
        cameras.append(
            {
                "camera_id": camera.camera_id,
                "video": plan.layout.relative(plan.layout.clip_video(plan.clip_name, camera.camera_id)),
                "source_path": plan.layout.relative(camera.source_path),
                "offset_sec": camera.offset_sec,
                "source_fps": camera.source_info.fps,
                "source_frame_start": camera.frame_indices[0],
                "source_frame_end": camera.frame_indices[-1],
                "letterbox": letterbox,
                # Absent from clips that show the pictures as recorded.
                **(
                    {}
                    if camera.correction is None
                    else {"lens_free": camera.correction.manifest()}
                ),
            }
        )
    return {
        "schema_version": CLIP_SCHEMA_VERSION,
        "created_by": HUMAN_AUTHOR,
        "clip_id": plan.layout.clip_id(plan.clip_name),
        "fps": plan.fps,
        "num_frames": plan.num_frames,
        "width": plan.width,
        "height": plan.height,
        "global_start_sec": plan.global_start_sec,
        "global_end_sec": plan.global_end_sec,
        "camera_ids": [camera.camera_id for camera in plan.cameras],
        "video_paths": [camera["video"] for camera in cameras],
        "cameras": cameras,
        "exported_at": utc_now_iso(),
    }


def _verify_exported_video(video_path: Path, plan: ClipExportPlan) -> None:
    info = probe_video_info(video_path)
    problems: list[str] = []
    if info.frame_count != plan.num_frames:
        problems.append(f"frame_count {info.frame_count} != {plan.num_frames}")
    if (info.width, info.height) != (plan.width, plan.height):
        problems.append(
            f"resolution {info.width}x{info.height} != {plan.width}x{plan.height}"
        )
    if abs(info.fps - plan.fps) > 0.01:
        problems.append(f"fps {info.fps} != {plan.fps}")
    if problems:
        raise RuntimeError(
            f"Exported video {video_path} violates the pipeline contract: "
            f"{'; '.join(problems)}"
        )


def verify_existing_export(plan: ClipExportPlan, settings: ExportSettings) -> bool:
    """Return True only for a completed export matching the current frame plan.

    Missing/empty destinations need encoding. Conflicting or partial outputs are
    errors, never silently skipped or overwritten. The manifest must use the
    exact canonical schema and all exported fields must match.
    """
    directory = plan.layout.clip_dir(plan.clip_name)
    plan.layout.relative(directory)
    if not directory.exists() or (directory.is_dir() and not any(directory.iterdir())):
        return False
    manifest = directory / CLIP_MANIFEST_FILENAME
    if not manifest.is_file():
        raise ValueError(
            f"{plan.clip_name}: incomplete output (clip.json missing); move it aside or explicitly enable overwrite"
        )
    saved = load_json(manifest)
    expected = build_clip_manifest(plan)
    if not isinstance(saved, dict) or set(saved) != set(expected):
        raise ValueError(
            f"{plan.clip_name}: existing clip.json does not use the exact "
            "canonical schema; explicitly enable overwrite to replace"
        )
    differences = [
        key
        for key, value in expected.items()
        if key != "exported_at" and saved.get(key) != value
    ]
    if differences:
        raise ValueError(
            f"{plan.clip_name}: existing export differs from current edit/settings: {', '.join(differences)}; explicitly enable overwrite to replace"
        )
    parsed = ClipManifest.load(directory)
    for camera in plan.cameras:
        _verify_exported_video(parsed.media_path(camera.camera_id), plan)
    return True


def _encode_cameras(
    plan: ClipExportPlan,
    media_dir: Path,
    crf: int,
    encoder: X264 | Nvenc,
    at_once: int,
    on_progress: Callable[[int, int], None] | None,
) -> None:
    # A second attempt replaces the files of the first one.
    media_dir.mkdir(parents=True, exist_ok=True)
    total = plan.num_frames * len(plan.cameras)
    written = 0
    errors: list[BaseException] = []
    counting = threading.Lock()

    def on_frame() -> None:
        nonlocal written
        with counting:
            if errors:  # without one of its cameras the clip is of no use
                raise errors[0]
            written += 1
            if on_progress is not None:
                on_progress(written, total)

    def write(camera: CameraExportPlan) -> None:
        video_path = media_dir / f"{camera.camera_id}.mp4"
        try:
            _write_camera_video(camera, plan, video_path, crf, encoder, on_frame)
            _verify_exported_video(video_path, plan)
        except Exception as error:
            errors.append(error)
            raise

    with ThreadPoolExecutor(at_once, thread_name_prefix="encode") as pool:
        try:
            for future in [pool.submit(write, camera) for camera in plan.cameras]:
                future.result()
        except BaseException as error:  # an interruption reaches only this thread
            errors.append(error)
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def encode_clip(
    plan: ClipExportPlan,
    directory: Path,
    *,
    crf: int,
    encoder: Literal["gpu", "cpu"] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_cpu: Callable[[str], None] | None = None,
) -> None:
    """Encode and check a clip in a private directory before publication.

    Args:
        encoder: What writes the videos, the GPU or the CPU. If it is not given, the
            GPU does, or else the CPU if the GPU cannot. Whatever is chosen, a camera
            with other pixels than 8 bit 4:2:0, or larger pictures than the clip, is
            converted and encoded on the CPU, and the log says why.
        on_progress: Called with the frames written so far and the frames of all
            cameras. The calls come from several threads, one at a time.
        on_cpu: Called with the reason if the GPU cannot be used. The CPU takes twice
            as long, and ten times as long while other programs use it.

    Raises:
        GpuVideoUnavailable: The chosen GPU cannot be used.
        av.FFmpegError: The chosen GPU, or the CPU, failed.
    """
    manifest = build_clip_manifest(plan)
    ClipManifest.from_dict(manifest, clip_dir=plan.layout.clip_dir(plan.clip_name))
    LOGGER.info("Exporting %s: %s frames", plan.clip_name, plan.num_frames)
    cameras = len(plan.cameras)
    encode = partial(_encode_cameras, plan, directory / "media", crf)
    if encoder != "cpu":
        try:
            redrawn = any(_is_redrawn(camera, plan) for camera in plan.cameras)
            pixels = plan.width * plan.height
            with reserve_gpu_video(cameras, pixels=pixels, redrawn=redrawn) as at_once:
                try:
                    encode(Nvenc(min(crf + CQ_ABOVE_CRF, 51)), at_once, on_progress)
                finally:
                    if redrawn:
                        release_unused_gpu_memory()
        except (GpuVideoUnavailable, av.FFmpegError) as error:
            if encoder == "gpu":
                raise
            reason = str(error)
            if not isinstance(error, GpuVideoUnavailable):
                reason = f"GPU での処理に失敗しました（{reason}）"
            LOGGER.info("%s is encoded on the CPU: %s", plan.clip_name, reason)
            if on_cpu is not None:
                on_cpu(reason)
            encoder = "cpu"
    if encoder == "cpu":
        threads = max(1, len(os.sched_getaffinity(0)) // cameras)
        encode(X264(crf, threads=threads), cameras, on_progress)
    save_json_atomic(manifest, directory / CLIP_MANIFEST_FILENAME)


def publish_export(staged: Path, plan: ClipExportPlan, *, overwrite: bool) -> ClipExportResult:
    """Publish a complete directory without exposing an intermediate absence."""
    layout = plan.layout
    destination = layout.clip_dir(plan.clip_name)
    manifest_path = layout.clip_json(plan.clip_name)
    for path in (staged / CLIP_MANIFEST_FILENAME, *sorted((staged / "media").iterdir())):
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    sync_directory(staged / "media")
    sync_directory(staged)
    sync_directory(staged.parent)
    with match_lock(layout):
        layout.relative(destination)
        layout.clips_dir.mkdir(exist_ok=True)
        sync_directory(layout.root)
        if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
            raise ValueError(f"{plan.clip_name}: destination is not an ordinary directory")
        if destination.is_dir() and any(destination.iterdir()):
            if not overwrite:
                raise ValueError(f"{plan.clip_name}: destination already contains files")
            # The caller's staging directory receives the old export and is
            # discarded only after the new directory has been published.
            renameat2(staged, destination, flags=RENAME_EXCHANGE)
        else:
            staged.rename(destination)
        sync_directory(layout.clips_dir)
        sync_directory(staged.parent)
    return ClipExportResult(
        destination,
        [layout.clip_video(plan.clip_name, camera.camera_id) for camera in plan.cameras],
        manifest_path,
    )


def export_clip(
    plan: ClipExportPlan,
    settings: ExportSettings,
    *,
    on_progress: Callable[[int, int], None] | None = None,
) -> ClipExportResult:
    """Encode and publish one planned clip."""
    if not settings.overwrite and verify_existing_export(plan, settings):
        raise ValueError(f"{plan.clip_name}: clip directory is not empty; set overwrite=true to replace")
    with TemporaryDirectory(prefix=".clip-export-", dir=plan.layout.root) as temporary:
        directory = Path(temporary) / plan.clip_name
        encode_clip(plan, directory, crf=settings.crf, on_progress=on_progress)
        return publish_export(directory, plan, overwrite=settings.overwrite)


def export_clips(
    project: HumanAnnotationProject,
    settings: ExportSettings,
    *,
    infos: Sequence[VideoInfo] | None = None,
    clip_names: Sequence[str] | None = None,
) -> list[ClipExportResult]:
    """Plan and export several clips of a project.

    Args:
        project: Validated human annotation project.
        settings: Target format and destination.
        infos: Pre-probed per-source metadata (probed from disk when omitted).
        clip_names: Subset of clips to export (all clips when omitted).
    """
    if infos is None:
        infos = [probe_video_info(source.path) for source in project.sources]
    if clip_names is None:
        clips = list(project.clips)
    else:
        clips = [project.clips[project.clip_index_by_name(name)] for name in clip_names]
    if not clips:
        raise ValueError("no clips to export")

    results: list[ClipExportResult] = []
    for clip in clips:
        plan = plan_clip_export(project, infos, clip, settings)
        results.append(export_clip(plan, settings))
    return results


__all__ = [
    "build_clip_manifest",
    "CameraExportPlan",
    "ClipExportPlan",
    "ClipExportResult",
    "ExportSettings",
    "export_clip",
    "export_clips",
    "plan_clip_export",
    "verify_existing_export",
]
