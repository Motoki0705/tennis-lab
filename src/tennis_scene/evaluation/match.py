"""Match-local split assignments and scoring-only player identity references."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from src.tasks.base.annotation.contracts import Digest, Document
from src.tennis_scene.match_layout import (
    MatchLayout,
    validate_clip_name,
    validate_match_id,
)
from src.tennis_scene.player_identity_schema import validate_player_identity_rows

Split = Literal["train", "val", "test"]
_Text = Annotated[str, StringConstraints(pattern=r"\S")]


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

    def names_tracks_of(
        self, tracking: Mapping[str, Any], provenance: Mapping[str, Any]
    ) -> bool:
        """Whether the rows name this tracking artifact, or the one it was converted from."""
        return (self.tracking_artifact_id, self.tracking_sha256) in (
            (tracking["artifact_id"], tracking["sha256"]),
            (
                provenance.get("original_artifact_id"),
                provenance.get("original_artifact_sha256"),
            ),
        )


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


class VisualHitterLabel(Document):
    clip_name: str
    source_event_id: _Text
    frame: Annotated[int, Field(ge=0)]
    subtype: _Text
    player_id: _Text | None
    visibility_status: Literal["confirmed", "confirmed_with_track_gap", "unidentifiable"]
    audit_note: _Text
    missing_reason: Literal["unidentifiable", "no_match_player_identity"] | None

    def model_post_init(self, context: Any) -> None:
        validate_clip_name(self.clip_name)
        if (self.player_id is None) != (self.missing_reason is not None) or (
            (self.visibility_status == "unidentifiable") != (self.missing_reason == "unidentifiable")
        ):
            raise ValueError("Visual hitter identity, visibility and exclusion reason disagree")


class VisualHitterReference(Document):
    schema_version: Literal[1]
    match_id: str
    source_labels_sha256: Digest
    labels: Annotated[list[VisualHitterLabel], Field(min_length=1)]

    def model_post_init(self, context: Any) -> None:
        validate_match_id(self.match_id)
        if len({(row.clip_name, row.source_event_id) for row in self.labels}) != len(self.labels):
            raise ValueError("Duplicate visual hitter reference event")


def read_visual_hitter_reference(
    layout: MatchLayout, identities: PlayerIdentityReference,
) -> tuple[VisualHitterReference, str]:
    path = layout.evaluation_visual_hitters_json
    layout.relative(path)
    raw = path.read_bytes()
    reference = VisualHitterReference.model_validate_json(raw)
    if reference.match_id != layout.match_id or identities.match_id != layout.match_id:
        raise ValueError("Visual hitter reference does not belong to the match")
    for row in reference.labels:
        clip = identities.clips.get(row.clip_name)
        if clip is None or row.frame >= clip.num_frames or (
            row.player_id is not None and row.player_id not in identities.registry_ids
        ):
            raise ValueError(f"{row.clip_name}/{row.source_event_id}: visual hitter reference disagrees with the match frame grid or player IDs")
    return reference, sha256(raw).hexdigest()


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
