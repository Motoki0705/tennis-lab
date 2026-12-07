"""Read-only correspondence between original footage, intervals and exports."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.human_annotation.export import (
    ExportSettings,
    build_clip_manifest,
    plan_clip_export,
)
from src.tennis_scene.human_annotation.project import Clip, HumanAnnotationProject
from src.tennis_scene.human_annotation.timeline import source_frame_index
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.utils.io import load_json
from src.utils.video import VideoInfo


def frame_correspondence(
    project: HumanAnnotationProject, infos: Sequence[VideoInfo], time: float
) -> dict[str, Any]:
    """Use the same nearest-frame mapping as the paused image API (0 based)."""
    if not math.isfinite(time):
        raise ValueError("共通時刻は有限値で指定してください。")
    cameras = []
    for source, info in zip(project.sources, infos, strict=True):
        index = source_frame_index(
            time,
            offset_sec=source.offset_sec,
            fps=info.fps,
            frame_count=info.frame_count,
        )
        cameras.append(
            {
                "camera_id": source.camera_id,
                "offset_sec": source.offset_sec,
                "local_time_sec": time + source.offset_sec,
                "frame_index": index,
                "frame_time_sec": None if index is None else index / info.fps,
                "coverage_sec": (
                    -source.offset_sec,
                    info.frame_count / info.fps - source.offset_sec,
                ),
                "available": index is not None,
            }
        )
    return {
        "global_time_sec": time,
        "cameras": cameras,
        "containing_clips": [
            clip.name for clip in project.clips if clip.contains(time)
        ],
    }


def _inspect_clip(
    project: HumanAnnotationProject,
    infos: Sequence[VideoInfo],
    clip: Clip,
    layout: MatchLayout,
) -> dict[str, Any]:
    directory = layout.clip_dir(clip.clip_key)
    manifest_path = layout.clip_json(clip.clip_key)
    result: dict[str, Any] = {
        **clip.to_dict(),
        "clip_id": layout.clip_id(clip.clip_key),
        "manifest_path": str(manifest_path),
        "state": "unexported",
        "reason": "clip.jsonがありません。保存した区間と切出済み動画は別です。",
        "export": None,
    }
    if not manifest_path.is_file():
        if directory.exists() and any(directory.iterdir()):
            result.update(
                state="incomplete",
                reason="出力先にファイルがありますがclip.jsonがありません。",
            )
        return result
    try:
        manifest = ClipManifest.load(directory)
        saved = load_json(manifest.manifest_path)
        settings = ExportSettings(
            layout.root, manifest.fps, manifest.width, manifest.height, 17, False
        )
        plan = plan_clip_export(project, infos, clip, settings)
        expected = build_clip_manifest(plan)
        differences = [
            key
            for key, value in expected.items()
            if key != "exported_at" and saved[key] != value
        ]
        result["export"] = {
            "fps": manifest.fps,
            "num_frames": manifest.num_frames,
            "width": manifest.width,
            "height": manifest.height,
            "cameras": list(manifest.cameras),
            "global_start_sec": saved["global_start_sec"],
            "global_end_sec": saved["global_end_sec"],
        }
        if differences:
            result.update(
                state="conflict",
                reason="保存projectとの不一致: " + ", ".join(differences),
            )
            return result
        missing = [
            camera
            for camera in manifest.camera_ids
            if not manifest.media_path(camera, must_exist=False).is_file()
        ]
        if missing:
            result.update(
                state="incomplete", reason="動画ファイル不足: " + ", ".join(missing)
            )
            return result
        result.update(
            state="exported",
            reason="保存区間・同期値・動画ファイルの存在が一致。",
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(state="invalid", reason=f"出力を確認できません: {error}")
    return result


def review_catalog(
    project: HumanAnnotationProject,
    infos: Sequence[VideoInfo],
    layout: MatchLayout,
    annotation_sha256: str,
) -> dict[str, Any]:
    """Compare saved intervals with their existing exported media."""
    with match_lock(layout, exclusive=False):
        clips = [_inspect_clip(project, infos, clip, layout) for clip in project.clips]
    return {
        "annotation_sha256": annotation_sha256,
        "clips_path": str(layout.clips_dir),
        "counts": dict(Counter(clip["state"] for clip in clips)),
        "clips": clips,
    }
