"""Serialized, revision-checked editing with atomic autosave and undo history."""

from __future__ import annotations

import threading
from copy import deepcopy
from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

from src.tennis_scene.human_annotation.project import (
    IDENTIFIER_PATTERN,
    Clip,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.score_chain import (
    broken_chain_clip_names,
    score_views,
    set_clip_score,
    set_match,
)
from src.tennis_scene.human_annotation.score_csv import import_scores
from src.tennis_scene.human_annotation.state import HumanAnnotationState
from src.tennis_scene.human_annotation.storage import (
    StaleAnnotationError,
    annotation_documents,
    load_annotation,
    save_annotation,
)
from src.tennis_scene.match_layout import MatchLayout
from src.utils.video import VideoInfo


class Edit(BaseModel):
    """One user operation against a specific saved revision."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int = Field(ge=0)
    action: Literal[
        "create",
        "update",
        "delete",
        "offsets",
        "undo",
        "redo",
        "set_score",
        "set_match",
        "import_scores",
    ]
    name: str | None = None
    new_name: str | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    offsets_sec: list[float] | None = None
    score: dict[str, Any] | None = None
    match: dict[str, Any] | None = None
    csv_text: str | None = None


class RevisionConflict(ValueError):
    """A stale browser must reload before changing the shared project."""


class EditPreview(TypedDict):
    """Consequences for other clips that a person may want to confirm."""

    revision: int
    # Entered counts that would be recalculated. Tentative fill-ins are not
    # listed: replacing them is the normal result of scoring the clip before.
    changed_clips: list[str]
    broken_chain_clips: list[str]


class Editor:
    """Save before publishing changes; failed writes never change live state."""

    HISTORY_LIMIT = 100

    def __init__(
        self,
        project: HumanAnnotationProject,
        infos: list[VideoInfo],
        layout: MatchLayout,
        *,
        read_only: bool = False,
    ) -> None:
        HumanAnnotationState(project, infos)
        self.infos = infos
        self.layout = layout
        saved, self.digest = load_annotation(layout)
        if annotation_documents(layout, saved) != annotation_documents(layout, project):
            raise RevisionConflict("試合の保存内容が変更されました。開き直してください。")
        self.project = saved
        self.read_only = read_only
        self.revision = 0
        self.lock = threading.RLock()
        self._undo: list[HumanAnnotationProject] = []
        self._redo: list[HumanAnnotationProject] = []

    def check_revision(self, revision: int) -> None:
        if revision != self.revision:
            raise RevisionConflict(
                "別の操作で更新されています。再読込してからやり直してください。"
            )

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            state = HumanAnnotationState(self.project, self.infos)
            return {
                "revision": self.revision,
                "read_only": self.read_only,
                "match_id": self.project.match_id,
                "match_path": str(self.layout.match_json),
                "sources": [
                    {
                        "camera_id": source.camera_id,
                        "source_path": str(source.path),
                        "offset_sec": source.offset_sec,
                        "fps": info.fps,
                        "frame_count": info.frame_count,
                        "duration_sec": info.frame_count / info.fps,
                        "width": info.width,
                        "height": info.height,
                    }
                    for source, info in zip(
                        self.project.sources, self.infos, strict=True
                    )
                ],
                "clips": [clip.to_dict() for clip in self.project.clips],
                "match": self.project.match.to_dict()
                if self.project.match is not None
                else None,
                "score_views": score_views(self.project),
                "extent": state.extent_sec(),
                "common": (
                    max(view.coverage_sec[0] for view in state.source_views()),
                    min(view.coverage_sec[1] for view in state.source_views()),
                ),
                "can_undo": bool(self._undo),
                "can_redo": bool(self._redo),
            }

    def _candidate(self, request: Edit) -> HumanAnnotationProject:
        if self.read_only:
            raise PermissionError("読取専用レビューではprojectを変更できません。")
        self.check_revision(request.revision)
        candidate = deepcopy(self.project)
        if request.action in {"undo", "redo"}:
            history = self._undo if request.action == "undo" else self._redo
            if not history:
                raise ValueError("取り消し／やり直しできる操作がありません。")
            candidate = deepcopy(history[-1])
        elif request.action == "offsets":
            offsets = request.offsets_sec
            if offsets is None or len(offsets) != len(candidate.sources):
                raise ValueError("全カメラのオフセットを指定してください。")
            for source, offset in zip(candidate.sources, offsets, strict=True):
                source.offset_sec = offset
        elif request.action == "delete":
            candidate.clips.pop(candidate.clip_index_by_name(request.name or ""))
        elif request.action == "set_score":
            if "score" not in request.model_fields_set:
                raise ValueError(
                    "score を指定してください。未入力に戻す場合は null を指定してください。"
                )
            set_clip_score(candidate, request.name or "", request.score)
        elif request.action == "set_match":
            if "match" not in request.model_fields_set:
                raise ValueError("match を指定してください。")
            set_match(
                candidate,
                MatchSettings.from_dict(request.match)
                if request.match is not None
                else None,
            )
        elif request.action == "import_scores":
            if request.csv_text is None:
                raise ValueError("CSV を指定してください。")
            import_scores(candidate, request.csv_text)
        else:
            if request.start_sec is None or request.end_sec is None:
                raise ValueError("開始・終了時刻を指定してください。")
            if request.action == "create":
                key = candidate.next_clip_name(self.layout.clip_names())
                candidate.clips.append(
                    Clip(request.new_name or key, request.start_sec, request.end_sec, key=key)
                )
            else:
                index = candidate.clip_index_by_name(request.name or "")
                clip = candidate.clips[index]
                name = request.new_name or clip.name
                if any(other.name == name for other in candidate.clips if other is not clip):
                    raise ValueError(f"「{name}」という名前のクリップがすでにあります。")
                if IDENTIFIER_PATTERN.fullmatch(name) is None:
                    raise ValueError(
                        "クリップの名前には半角の英数字と . _ - を使ってください（先頭は英数字）。"
                    )
                candidate.clips[index] = replace(
                    clip,
                    name=name,
                    key=clip.clip_key,
                    start_sec=request.start_sec,
                    end_sec=request.end_sec,
                )
        errors = candidate.validate()
        if errors:
            raise ValueError("; ".join(errors))
        return candidate

    def preview(self, request: Edit) -> EditPreview:
        with self.lock:
            if request.action in {"offsets", "undo", "redo"}:
                raise ValueError(
                    "クリップ・カウント・試合設定の編集を指定してください。"
                )
            candidate = self._candidate(request)
            already_broken = set(broken_chain_clip_names(self.project))
            if (
                request.action == "update"
                and request.name in already_broken
                and request.new_name
            ):
                already_broken.add(request.new_name)
            changed_clips: list[str] = []
            if request.action in {"set_score", "set_match"}:
                changed_clips = [
                    old.name
                    for old, new in zip(
                        self.project.clips, candidate.clips, strict=True
                    )
                    if old.score is not None
                    and old.score.status not in ("auto", "not_point")
                    and old.score != new.score
                    and (request.action != "set_score" or old.name != request.name)
                ]
            return {
                "revision": self.revision,
                "changed_clips": changed_clips,
                "broken_chain_clips": [
                    name
                    for name in broken_chain_clip_names(candidate)
                    if name not in already_broken
                ],
            }

    def edit(self, request: Edit) -> dict[str, Any]:
        with self.lock:
            candidate = self._candidate(request)
            try:
                digest = save_annotation(self.layout, candidate, expected_digest=self.digest)
            except StaleAnnotationError as error:
                raise RevisionConflict(str(error)) from error
            self.digest = digest
            if request.action == "undo":
                self._undo.pop()
                self._redo.append(self.project)
            elif request.action == "redo":
                self._redo.pop()
                self._undo.append(self.project)
            else:
                self._undo.append(self.project)
                self._undo = self._undo[-self.HISTORY_LIMIT :]
                self._redo.clear()
            self.project = candidate
            self.revision += 1
            return self.snapshot()
