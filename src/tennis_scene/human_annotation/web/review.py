"""Read-only comparison of the saved intervals with their exported clips."""

from __future__ import annotations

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
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.utils.io import load_json
from src.utils.video import VideoInfo

# What the annotator can recognize, for the manifest fields that may differ.
_FIELD_LABELS = {
    "global_start_sec": "開始",
    "global_end_sec": "終了",
    "num_frames": "長さ",
    "cameras": "カメラの時差・元動画・レンズの校正",
    "camera_ids": "カメラの構成",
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
        "reason": "まだ動画を作っていません。",
        "export": None,
    }
    if not manifest_path.is_file():
        if directory.exists() and any(directory.iterdir()):
            result.update(
                state="incomplete",
                reason="作りかけのファイルがあります（clip.json がありません）。",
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
                reason="動画を作ったあとに変わったもの: "
                + "、".join(_FIELD_LABELS.get(key, key) for key in differences),
            )
            return result
        missing = [
            camera
            for camera in manifest.camera_ids
            if not manifest.media_path(camera, must_exist=False).is_file()
        ]
        if missing:
            result.update(
                state="incomplete",
                reason="動画ファイルがありません: " + "、".join(missing),
            )
            return result
        result.update(
            state="exported",
            reason="いまの区間と時差で作った動画があります。",
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(state="invalid", reason=f"動画の記録を読めません: {error}")
    return result


def review_catalog(
    project: HumanAnnotationProject,
    infos: Sequence[VideoInfo],
    layout: MatchLayout,
    annotation_sha256: str,
) -> dict[str, Any]:
    """Compare saved intervals with their existing exported media.

    On a busy disk this can take a minute. Every clip is locked by itself, so
    that a save does not have to wait for all of them.
    """
    clips = []
    for clip in project.clips:
        with match_lock(layout, exclusive=False):
            clips.append(_inspect_clip(project, infos, clip, layout))
    return {
        "annotation_sha256": annotation_sha256,
        "clips_path": str(layout.clips_dir),
        "counts": dict(Counter(clip["state"] for clip in clips)),
        "clips": clips,
    }
