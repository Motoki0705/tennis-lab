"""Match-local split assignments and scoring-only player identity references."""

from __future__ import annotations

from hashlib import sha256
from typing import Annotated, Any, Literal

from pydantic import Field

from src.tasks.base.annotation.contracts import Digest, Document
from src.tennis_scene.match_layout import (
    MatchLayout,
    validate_clip_name,
    validate_match_id,
)
from src.tennis_scene.player_identity_schema import validate_player_identity_rows

Split = Literal["train", "val", "test"]


class EvaluationSplits(Document):
    train: list[str]
    val: list[str]
    test: list[str]

    def model_post_init(self, context: Any) -> None:
        all_clips = self.train + self.val + self.test
        for clip in all_clips:
            validate_clip_name(clip)
        if not all_clips or len(set(all_clips)) != len(all_clips):
            raise ValueError("Evaluation splits require unique clip names")

    def assignments(self) -> dict[str, Split]:
        return {
            **dict.fromkeys(self.train, "train"),
            **dict.fromkeys(self.val, "val"),
            **dict.fromkeys(self.test, "test"),
        }


class MatchEvaluationSplits(Document):
    schema_version: Literal[1]
    match_id: str
    splits: EvaluationSplits


class ClipIdentityReference(Document):
    num_frames: Annotated[int, Field(gt=0)]
    tracking_artifact_id: Digest
    tracking_sha256: Digest
    per_player: Annotated[list[dict[str, Any]], Field(min_length=1)]


class PlayerIdentityReference(Document):
    schema_version: Literal[1]
    match_id: str
    source: Literal["annotation"]
    method: Annotated[str, Field(min_length=1)]
    registry_ids: Annotated[list[str], Field(min_length=1)]
    source_annotation_sha256: Digest
    visual_review_sha256: Digest
    clips: Annotated[dict[str, ClipIdentityReference], Field(min_length=1)]

    def model_post_init(self, context: Any) -> None:
        validate_match_id(self.match_id)
        if any(not identity.strip() for identity in self.registry_ids) or len(
            set(self.registry_ids)
        ) != len(self.registry_ids):
            raise ValueError("Identity reference requires distinct registry IDs")
        for name, clip in self.clips.items():
            validate_clip_name(name)
            validate_player_identity_rows(
                clip.per_player,
                self.registry_ids,
                frames=clip.num_frames,
                location=name,
            )


def read_match_splits(layout: MatchLayout) -> tuple[EvaluationSplits, str]:
    path = layout.evaluation_splits_json
    layout.relative(path)
    raw = path.read_bytes()
    document = MatchEvaluationSplits.model_validate_json(raw)
    if (
        document.match_id != layout.match_id
        or document.splits.assignments().keys() != set(layout.clip_names())
    ):
        raise ValueError(
            "Evaluation splits disagree with the match ID or clip inventory"
        )
    return document.splits, sha256(raw).hexdigest()


def read_player_identity_reference(layout: MatchLayout) -> PlayerIdentityReference:
    path = layout.evaluation_player_identity_json
    layout.relative(path)
    reference: PlayerIdentityReference = PlayerIdentityReference.model_validate_json(
        path.read_bytes()
    )
    if reference.match_id != layout.match_id or reference.clips.keys() != set(
        layout.clip_names()
    ):
        raise ValueError(
            "Identity reference disagrees with the match ID or clip inventory"
        )
    return reference
