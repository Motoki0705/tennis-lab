"""Check physical frame ranges, source recordings and training membership."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.tasks.event_vlm.schema import Split
from src.tasks.event_vlm.sources import SourceSpan, require_disjoint_splits

from .chat import Example


@dataclass(frozen=True)
class ClipOrigin:
    split: Split
    recordings: tuple[str, ...]
    meiji_spans: tuple[SourceSpan, ...] = ()
    youtube_id: str | None = None


def check_isolation(
    partitions: Mapping[Split, Sequence[Example]],
    origins: Mapping[str, ClipOrigin],
    teacher_ids: set[str],
) -> dict[str, Any]:
    """Reject any byte-identical media across sources or evaluation boundaries."""
    spans = [span for clip in origins.values() for span in clip.meiji_spans]
    require_disjoint_splits(spans)
    youtube_splits: dict[str, Split] = {}
    web_recording_splits: dict[str, Split] = {}
    meiji_assets: set[str] = set()
    web_assets: set[str] = set()
    for clip in origins.values():
        if clip.youtube_id is None:
            meiji_assets.update(clip.recordings)
            continue
        if youtube_splits.setdefault(clip.youtube_id, clip.split) != clip.split:
            raise ValueError(f"YouTube recording crosses splits: {clip.youtube_id}")
        for digest in clip.recordings:
            if web_recording_splits.setdefault(digest, clip.split) != clip.split:
                raise ValueError(f"Identical Web source bytes cross splits: {digest}")
        web_assets.update(clip.recordings)
    if meiji_assets & web_assets:
        raise ValueError("Meiji and Web share original recording bytes")
    raw_meiji_count, raw_web_count = len(meiji_assets), len(web_assets)

    seen_ids = set()
    adopted = set()
    media_splits: dict[str, Split] = {}
    counts = {}
    for split, examples in partitions.items():
        counts[split] = len(examples)
        for example in examples:
            candidate = example.candidate
            key, clip_id = candidate.candidate_id, candidate.clip_id
            origin = origins[clip_id]
            web = candidate.source == "web_annotation"
            if (candidate.split, example.window.split, origin.split) != (split,) * 3:
                raise ValueError(f"Candidate or media crosses split: {key}")
            if web != (origin.youtube_id is not None):
                raise ValueError(
                    f"Candidate source and recording lineage disagree: {key}"
                )
            if key in seen_ids:
                raise ValueError(f"Repeated SFT candidate: {key}")
            seen_ids.add(key)
            if example.teacher is not None:
                if split != "train" or web:
                    raise ValueError(
                        f"Held-out or Web teacher is assigned to SFT: {key}"
                    )
                adopted.add(key)
            for view in example.window.camera_views:
                for digest in (view.source.sha256, view.video.sha256):
                    if media_splits.setdefault(digest, split) != split:
                        raise ValueError(
                            f"Identical clip or window bytes cross splits: {digest}"
                        )
                    (web_assets if web else meiji_assets).add(digest)
    if meiji_assets & web_assets:
        raise ValueError("Meiji and Web share source clip or window bytes")
    if adopted != teacher_ids:
        raise ValueError("SFT teachers differ from the accepted train pilot")
    return {
        "schema": "event_vlm.sft_isolation.v1",
        "candidate_counts": counts,
        "clip_counts": dict(Counter(clip.split for clip in origins.values())),
        "meiji_source_spans": len(spans),
        "meiji_recording_digests": raw_meiji_count,
        "web_recording_digests": raw_web_count,
        "web_youtube_videos_by_split": dict(Counter(youtube_splits.values())),
        "unique_clip_or_window_digests": len(media_splits),
        "train_teachers": len(adopted),
        "held_out_teachers": 0,
        "source_or_split_collisions": 0,
    }
