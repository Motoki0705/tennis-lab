"""Single background worker; sync proposals never silently modify the project."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.tennis_scene.human_annotation.audio_sync import propose_offsets
from src.tennis_scene.human_annotation.export import (
    ClipExportPlan,
    ExportSettings,
    plan_clip_export,
    verify_existing_export,
)
from src.tennis_scene.human_annotation.project import HumanAnnotationProject
from src.tennis_scene.human_annotation.web.audio import AudioLibrary
from src.tennis_scene.human_annotation.web.exporting import (
    ExportCancelled,
    export_interruptibly,
)
from src.tennis_scene.human_annotation.web.service import Editor

LOGGER = logging.getLogger(__name__)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=0)
    kind: Literal["sync", "export"]
    reference: int = Field(default=0, ge=0)
    clip_names: list[str] | None = None
    # Replace existing files of the named clips; never implied by the page.
    overwrite: bool = False


class Jobs:
    """At most one running job; encoding runs in a cancellable child process."""

    def __init__(
        self, editor: Editor, export: ExportSettings, audio: AudioLibrary | None
    ) -> None:
        self.editor = editor
        self.export = export
        self.audio = audio
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="human-annotation-job"
        )
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._state: dict[str, Any] = {"status": "idle"}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._state)

    def _update(self, **values: Any) -> None:
        with self._lock:
            self._state.update(values)

    def start(self, request: JobRequest) -> dict[str, Any]:
        with self._lock, self.editor.lock:
            if self.editor.read_only:
                raise PermissionError("読取専用レビューでは同期計算・書き出しを実行できません。")
            if self._state["status"] == "running":
                raise ValueError("処理中です。完了またはキャンセルを待ってください。")
            self.editor.check_revision(request.revision)
            project = deepcopy(self.editor.project)
            if request.reference >= len(project.sources):
                raise ValueError("基準カメラが存在しません。")
            if request.overwrite and not request.clip_names:
                raise ValueError("置き換えるクリップを指定してください。")
            self._cancel.clear()
            self._state = {
                "kind": request.kind,
                "status": "running",
                "revision": request.revision,
                "completed": 0,
                "skipped": [],
                "message": "準備中",
            }
            work = self._sync if request.kind == "sync" else self._export

            def run() -> None:
                try:
                    work(project, request)
                    self._update(
                        status="cancelled" if self._cancel.is_set() else "done"
                    )
                except ExportCancelled:
                    self._update(
                        status="cancelled",
                        message="書き出しを停止し、途中ファイルを削除しました。",
                    )
                except Exception as error:
                    LOGGER.exception("Human Annotation job failed")
                    self._update(status="failed", message=str(error))

            self._executor.submit(run)
            return self.snapshot()

    def _sync(self, project: HumanAnnotationProject, request: JobRequest) -> None:
        assert self.audio is not None, "only a read-only server has no audio library"

        def waiting(camera_id: str, fraction: float) -> None:
            self._update(
                message=f"{camera_id} の音声を読み取っています", fraction=fraction
            )

        tracks = self.audio.wait(self._cancel, waiting)
        if tracks is None:
            self._cancel.set()  # also when the server closes while reading
            return
        self._update(message="音を照合しています", fraction=1.0)
        proposal = propose_offsets(
            tracks,
            [source.offset_sec for source in project.sources],
            reference_index=request.reference,
            # Saved clips refer to the shared clock, so it may move only before
            # the first one exists.
            rebase=not project.clips,
        )
        if not self._cancel.is_set():
            self._update(
                offsets_sec=proposal.offsets_sec,
                qualities=proposal.qualities,
                reference=proposal.reference_index,
            )

    def _export(self, project: HumanAnnotationProject, request: JobRequest) -> None:
        settings = replace(
            self.export, overwrite=self.export.overwrite or request.overwrite
        )
        names = request.clip_names
        clips = (
            project.clips
            if names is None
            else [project.clips[project.clip_index_by_name(name)] for name in names]
        )
        if not clips or len({clip.name for clip in clips}) != len(clips):
            raise ValueError("書き出すクリップを重複なく選択してください。")
        # Validate the entire batch before the first file is written.
        plans = [
            plan_clip_export(project, self.editor.infos, clip, settings)
            for clip in clips
        ]
        labels = {plan.clip_name: clip.name for plan, clip in zip(plans, clips, strict=True)}
        pending = []
        skipped = []
        for plan in plans:
            if self._cancel.is_set():
                raise ExportCancelled()
            if not settings.overwrite and verify_existing_export(plan, settings):
                skipped.append(plan.clip_name)
            else:
                pending.append(plan)
        self._update(
            total=len(pending),
            skipped=skipped,
            frames_completed=0,
            frames_total=0,
            # Whole-batch counters give a steady remaining-time estimate.
            batch_frames_completed=0,
            batch_frames_total=sum(
                plan.num_frames * len(plan.cameras) for plan in pending
            ),
        )
        finished_frames = 0
        for index, plan in enumerate(pending):
            if self._cancel.is_set():
                raise ExportCancelled()
            clip_frames = plan.num_frames * len(plan.cameras)
            self._update(
                clip=labels[plan.clip_name],
                message=f"{labels[plan.clip_name]} を準備しています ({index + 1}/{len(pending)})",
                frames_completed=0,
                frames_total=clip_frames,
            )

            def progress(
                camera: str,
                completed: int,
                total: int,
                plan: ClipExportPlan = plan,
                index: int = index,
                finished_frames: int = finished_frames,
            ) -> None:
                camera_index = next(
                    i for i, item in enumerate(plan.cameras) if item.camera_id == camera
                )
                done = camera_index * total + completed
                self._update(
                    message=f"{labels[plan.clip_name]} / {camera}: {completed}/{total} フレーム ({index + 1}/{len(pending)} クリップ)",
                    frames_completed=done,
                    batch_frames_completed=finished_frames + done,
                )

            export_interruptibly(plan, settings, self._cancel, progress)
            finished_frames += clip_frames
            self._update(completed=index + 1, batch_frames_completed=finished_frames)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                self._cancel.set()
                self._state["message"] = (
                    "キャンセル要求済み。エンコード停止と途中ファイルの削除を行っています。"
                    if self._state["kind"] == "export"
                    else "キャンセル要求済み。"
                )
            return self.snapshot()

    def close(self) -> None:
        self._cancel.set()
        self._executor.shutdown(wait=True)
