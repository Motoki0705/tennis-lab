"""Take finished clip annotations into a new build instead of running Codex."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from src.tasks.base.annotation.contracts import Document
from src.tennis_scene.human_annotation.export import (
    ClipExportPlan,
    ExportSettings,
    verify_existing_export,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_tracking.schema import PlayersPerSide
from src.utils.checksum import dual_sha256

from .ai_annotation import (
    Annotation,
    ball_positions,
    check_annotation,
    clip_facts,
    read_document,
    save_annotation,
)
from .inputs import copy_verified
from .progress import StageResult

if TYPE_CHECKING:
    from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip


class ImportedClip(Document):
    """One finished annotation with its author and the videos that the author saw."""

    schema_version: Literal[1]
    clip: str
    model: str = Field(min_length=1)
    effort: str = Field(min_length=1)
    media_sha256: dict[str, str]
    annotation: Annotation


@dataclass(frozen=True)
class ImportedAnnotations:
    source: MatchLayout
    clips: Mapping[str, ImportedClip]
    digests: Mapping[str, str]

    @classmethod
    def open(
        cls, directory: Path, source: MatchLayout, names: Sequence[str]
    ) -> ImportedAnnotations:
        """Read ``<clip>.json`` of every selected clip."""
        files = {name: directory / f"{name}.json" for name in names}
        missing = [name for name, path in files.items() if not path.is_file()]
        if missing:
            raise ValueError("Clips without an annotation: " + ", ".join(missing))
        clips, digests = {}, {}
        for name, path in files.items():
            raw = path.read_bytes()
            try:
                clips[name] = read_document(raw, ImportedClip, path.name)
                if clips[name].clip != name:
                    raise ValueError(f"the annotation belongs to {clips[name].clip}")
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from None
            digests[name] = sha256(raw).hexdigest()
        return cls(source, clips, digests)

    def identity(self) -> dict[str, dict[str, str]]:
        return {"imported_sha256": dict(self.digests)}

    def media(
        self, output: MatchLayout, plan: ClipExportPlan, settings: ExportSettings
    ) -> StageResult:
        """Copy the videos that were annotated. A new export would have other pixels."""
        name = plan.clip_name
        if not verify_existing_export(plan, settings):
            raise ValueError(f"{name}: the match has no exported clip to go with it")
        expected = self.clips[name].media_sha256
        cameras = [camera.camera_id for camera in plan.cameras]
        if set(expected) != set(cameras):
            raise ValueError(f"{name}: the annotation covers other cameras")
        manifest = self.source.clip_json(name)
        files = {
            manifest: dual_sha256(manifest),
            **{
                self.source.clip_video(name, camera): expected[camera]
                for camera in cameras
            },
        }
        copies = {}
        for path, digest in files.items():
            destination = output.root / self.source.relative(path)
            copy_verified(path, destination, digest, output)
            copies[destination] = digest
        return StageResult(tuple(copies), digests=copies)

    def annotation(
        self,
        output: MatchLayout,
        clip: PreparedDatasetClip,
        workspace: Path,
        *,
        players_per_side: PlayersPerSide,
    ) -> StageResult:
        facts = clip_facts(clip, players_per_side)
        name = facts.clip
        imported = self.clips[name]
        if imported.media_sha256 != dict(clip.inputs.media_sha256):
            raise ValueError(f"{name}: the annotation belongs to other clip media")
        try:
            check_annotation(imported.annotation, facts)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
        model = {"model": imported.model, "effort": imported.effort}
        return save_annotation(
            output,
            workspace,
            name,
            imported.annotation,
            ball_positions(imported.annotation, clip, facts, model),
            model=model,
            input_hash=self.digests[name],
            details={"imported_sha256": self.digests[name]},
        )
