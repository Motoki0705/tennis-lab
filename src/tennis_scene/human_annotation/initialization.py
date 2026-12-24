"""Create initial sync once, before saving a new project; resume verbatim."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.tennis_scene.configuration.human_annotation import HumanAnnotationRuntimeConfig
from src.tennis_scene.human_annotation.capture_sync import read_capture_sync
from src.tennis_scene.human_annotation.project import (
    ClipSource,
    HumanAnnotationProject,
)
from src.tennis_scene.human_annotation.review import require_matching_sources
from src.tennis_scene.human_annotation.storage import load_annotation, save_annotation
from src.utils.video.metadata import CreationTimeError, read_creation_time

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StartupNotice:
    message: str
    warning: bool = False


def initialize_recording_offsets(project: HumanAnnotationProject) -> StartupNotice:
    """Initialize a fresh project's sources together, or leave all at zero."""
    if project.clips or any(source.offset_sec != 0 for source in project.sources):
        raise ValueError("Recording-time initialization requires a fresh project")
    if not project.sources:
        raise ValueError("Recording-time initialization requires sources")
    timestamps: list[datetime] = []
    errors: list[str] = []
    for source in project.sources:
        try:
            timestamps.append(read_creation_time(source.path))
        except CreationTimeError as error:
            errors.append(f"{source.camera_id} ({source.path.name}): {error}")
    if errors:
        return StartupNotice(
            "録画開始時刻による同期の初期推定を行いませんでした。"
            "全カメラの時差を従来どおり0秒で開始します。"
            "音声同期または手動調整を利用してください。 " + " / ".join(errors),
            warning=True,
        )
    latest = max(timestamps)
    for source, timestamp in zip(project.sources, timestamps, strict=True):
        source.offset_sec = (latest - timestamp).total_seconds()
    references = ", ".join(
        source.camera_id for source in project.sources if source.offset_sec == 0
    )
    return StartupNotice(
        f"録画開始時刻から同期の初期値を設定しました（共通時刻0秒: {references} の先頭）。"
        "映像を確認し、必要に応じて音声同期または手動で調整してください。"
    )


def initialize_offsets(
    project: HumanAnnotationProject, match_root: Path
) -> StartupNotice:
    """Prefer offsets the recording app measured; otherwise use recording times."""
    capture = read_capture_sync(match_root, project.sources)
    if capture is None:
        return initialize_recording_offsets(project)
    if not capture.confident:
        fallback = initialize_recording_offsets(project)
        return StartupNotice(
            "撮影アプリの時刻合わせは信頼できないと記録されているため、使いませんでした"
            f"（{capture.note}）。{fallback.message}",
            warning=True,
        )
    for source in project.sources:
        source.offset_sec = capture.offsets_sec[source.camera_id]
    return StartupNotice(
        "撮影アプリが測った時差で同期を設定しました"
        f"（{capture.method}。{capture.note}）。"
        "打球の瞬間を1か所確かめれば、切り出しへ進めます。"
    )


def load_or_create_project(
    runtime: HumanAnnotationRuntimeConfig,
) -> tuple[HumanAnnotationProject, StartupNotice | None]:
    """Resume a match or register its camera sources."""
    layout = runtime.export.layout
    try:
        existing, _ = load_annotation(layout, recover=True)
    except FileNotFoundError:
        if any(path.exists() for path in layout.annotation_files):
            raise
    else:
        require_matching_sources(runtime, existing)
        return existing, None

    project = HumanAnnotationProject(
        match_id=layout.match_id,
        sources=[
            ClipSource(path=video, camera_id=camera_id)
            for video, camera_id in zip(
                runtime.video_paths, runtime.camera_ids, strict=True
            )
        ],
    )
    notice = initialize_offsets(project, layout.root)
    save_annotation(layout, project)
    LOGGER.log(logging.WARNING if notice.warning else logging.INFO, notice.message)
    return project, notice
