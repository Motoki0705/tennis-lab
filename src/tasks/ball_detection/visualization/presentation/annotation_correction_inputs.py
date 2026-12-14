"""Read proposal caches and Codex annotations without running inference."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.tasks.ball_detection.data.datasets.contracts import WebClip, WebFrame
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.base.annotation.contracts import Digest


class Correction(StrEnum):
    UNREVIEWED = "unreviewed"
    AGREE = "agree"
    RERANK = "rerank"
    MOVED = "moved"
    ADDED = "added"
    REMOVED = "removed"
    BOTH_NONE = "both_none"


CHANGES = frozenset(
    (Correction.RERANK, Correction.MOVED, Correction.ADDED, Correction.REMOVED)
)
_PRIORITY = {
    kind: i
    for i, kind in enumerate(
        (
            Correction.BOTH_NONE,
            Correction.AGREE,
            Correction.RERANK,
            Correction.ADDED,
            Correction.MOVED,
            Correction.REMOVED,
        )
    )
}


class _CacheModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Candidate(_CacheModel):
    center_px: list[float] = Field(min_length=2, max_length=2)
    score: float = Field(ge=0, le=1)
    # Retained caches optionally include blob diagnostics; drawing uses peaks.
    blob: dict[str, Any] | None = None


class CandidateIdentity(_CacheModel):
    video_sha256: Digest
    checkpoint_sha256: Digest
    threshold: float = Field(ge=0, le=1)
    max_peaks: int = Field(gt=0)


class CandidateFrame(_CacheModel):
    candidates: list[Candidate]


class CandidateCache(_CacheModel):
    schema_name: str = Field(alias="schema")
    proposals_only: bool
    identity: CandidateIdentity
    frames: dict[str, CandidateFrame]
    updated_at: str | None = None


def classify_frame(
    candidates: Sequence[Candidate],
    frame_annotation: WebFrame,
    radius_px: float,
) -> Correction:
    """Classify each track against score-ordered peaks, then take precedence.

    ``radius_px`` is already in source pixels; the reader scales the configured
    1920-pixel reference radius once. Null-position tracks participate as
    removed/both_none, including when another track has a position.
    """
    if isinstance(radius_px, bool) or not math.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius_px must be finite and positive")
    if not frame_annotation.reviewed:
        return Correction.UNREVIEWED
    if not frame_annotation.balls:
        return Correction.REMOVED if candidates else Correction.BOTH_NONE
    results: list[Correction] = []
    for ball in frame_annotation.balls:
        if ball.xy_native is None:
            kind = Correction.REMOVED if candidates else Correction.BOTH_NONE
        elif not candidates:
            kind = Correction.ADDED
        elif math.dist(candidates[0].center_px, ball.xy_native) <= radius_px:
            kind = Correction.AGREE
        elif any(
            math.dist(peak.center_px, ball.xy_native) <= radius_px
            for peak in candidates[1:]
        ):
            kind = Correction.RERANK
        else:
            kind = Correction.MOVED
        results.append(kind)
    return max(results, key=_PRIORITY.__getitem__)


def read_candidate_cache(payload: bytes, manifest: WebClip) -> CandidateCache:
    """The replaceable boundary for raw proposals, with no sorting or filling."""
    cache: CandidateCache = CandidateCache.model_validate(json.loads(payload))
    if cache.schema_name != "campaign_ball_candidates.v1":
        raise ValueError(f"unsupported candidate schema: {cache.schema_name}")
    if cache.proposals_only is not True:
        raise ValueError("candidate cache requires proposals_only=true")
    if cache.identity.video_sha256 != manifest.media_sha256:
        raise ValueError("candidate video identity does not match manifest SHA-256")
    if set(cache.frames) != {str(i) for i in range(manifest.frame_count)}:
        raise ValueError("candidate frames must cover every manifest frame exactly")
    for index, frame in cache.frames.items():
        peaks = frame.candidates
        if len(peaks) > cache.identity.max_peaks:
            raise ValueError(f"frame {index}: candidates exceed max_peaks")
        if any(a.score < b.score for a, b in zip(peaks, peaks[1:], strict=False)):
            raise ValueError(
                f"frame {index}: candidates must be in descending score order"
            )
        if any(
            not (
                0 <= peak.center_px[0] < manifest.native_size[0]
                and 0 <= peak.center_px[1] < manifest.native_size[1]
            )
            for peak in peaks
        ):
            raise ValueError(f"frame {index}: candidate position outside image")
    return cache


@dataclass(frozen=True)
class AnnotationComparison:
    dataset: BallDataset
    clip: CameraClip
    metadata: WebClip
    frames: tuple[WebFrame, ...]
    cache_path: Path
    cache_digest: str
    cache: CandidateCache
    radius_px: float
    corrections: tuple[Correction, ...]

    def input_manifest(self) -> dict[str, Any]:
        return {
            "candidate_cache": {
                "path": str(self.cache_path),
                "sha256": self.cache_digest,
            },
            "annotation": {
                "path": str(self.dataset.root / self.metadata.annotation),
                "sha256": self.dataset.file_digest(self.metadata.annotation),
                "original_sha256": self.metadata.annotation_sha256,
            },
            "dataset_digest": self.dataset.digest,
            "media_sha256": self.metadata.media_sha256,
            "checkpoint_sha256": self.cache.identity.checkpoint_sha256,
            "candidate_identity": self.cache.identity.model_dump(),
        }


def load_comparison(
    dataset: BallDataset, campaign_dir: Path, clip_id: str, *, radius_px: float
) -> AnnotationComparison:
    """Use the Web clip's original media identity and native coordinates."""
    clip = dataset.read_clip(f"chat_annotation/{clip_id}")
    meta = clip.metadata
    if not isinstance(meta, WebClip):
        raise ValueError("Comparison requires Web annotations")
    path = campaign_dir / "cache/cands_ball" / f"{clip_id}.json"
    if not path.resolve().is_relative_to(campaign_dir.resolve()):
        raise ValueError("Candidate cache outside campaign")
    payload = path.read_bytes()
    cache = read_candidate_cache(payload, meta)
    radius = radius_px * meta.native_size[0] / 1920
    frames = tuple(row for row in clip.rows if isinstance(row, WebFrame))
    if len(frames) != len(clip):
        raise ValueError("Missing Web frame rows")
    corrections = tuple(
        classify_frame(cache.frames[str(i)].candidates, row, radius)
        for i, row in enumerate(frames)
    )
    return AnnotationComparison(
        dataset,
        clip,
        meta,
        frames,
        path,
        hashlib.sha256(payload).hexdigest(),
        cache,
        radius,
        corrections,
    )


def class_counts(corrections: Sequence[Correction]) -> dict[str, int]:
    counts = Counter(corrections)
    return {kind.value: counts[kind] for kind in Correction}


def rank_clips(
    dataset: BallDataset, campaign_dir: Path, *, radius_px: float
) -> list[dict[str, Any]]:
    """Rank every Web clip with a candidate cache without decoding images."""
    paired = sorted(
        meta.clip_id.split("/", 1)[1]
        for meta in dataset.clips
        if (
            campaign_dir / "cache/cands_ball" / f"{meta.clip_id.split('/', 1)[1]}.json"
        ).is_file()
    )
    if not paired:
        raise ValueError("No Web clips have a matching candidate cache")
    rows: list[dict[str, Any]] = []
    for clip_id in paired:
        clip = load_comparison(dataset, campaign_dir, clip_id, radius_px=radius_px)
        counts = class_counts(clip.corrections)
        changed = sum(counts[kind] for kind in CHANGES)
        rows.append(
            {
                "clip_id": clip_id,
                "frame_count": len(clip.corrections),
                "class_counts": counts,
                "has_all_changes": all(counts[kind] > 0 for kind in CHANGES),
                "changed_ratio": changed / len(clip.corrections),
                "radius_source_px": clip.radius_px,
                "inputs": clip.input_manifest(),
            }
        )
    rows.sort(
        key=lambda row: (
            not row["has_all_changes"],
            -row["changed_ratio"],
            row["clip_id"],
        )
    )
    return rows
