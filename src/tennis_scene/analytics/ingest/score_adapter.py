"""Join the frozen timeline to the official Human Annotation point ledger."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isclose
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.ingest.annotation import (
    AnnotatedClip,
    AnnotatedMatch,
)
from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    MatchSettings,
    ScoreStatus,
)
from src.tennis_scene.human_annotation.score_chain import score_views
from src.tennis_scene.human_annotation.storage import load_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.utils.configuration import PathResolver, PathRole
from src.utils.tennis_scoring import ScoreCount, advance_point, match_over

TIME_TOLERANCE_SEC = 1e-9
POINT_KEY = "point"


class ScoreChainMismatch(ValueError):
    """A confirmed point disagrees with the preceding score or server."""

    def __init__(self, clip_name: str) -> None:
        super().__init__(
            f"{clip_name}: score chain or server order disagrees with the previous point"
        )
        self.clip_name = clip_name


@dataclass(frozen=True)
class PointIdentityHold:
    reason: str
    candidate_clip_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "candidate_clip_ids": list(self.candidate_clip_ids),
        }


@dataclass(frozen=True)
class ScoredClip:
    annotated_clip: AnnotatedClip
    recorded_score: ClipScore | None
    score_after: ScoreCount | None
    match_point_key: str | None
    start_error_sec: float
    end_error_sec: float
    point_identity_hold: PointIdentityHold | None = None

    @property
    def score_status(self) -> ScoreStatus | None:
        return self.recorded_score.status if self.recorded_score is not None else None

    @property
    def confirmed(self) -> ClipScore | None:
        if self.score_status == "confirmed":
            return self.recorded_score
        return None


@dataclass(frozen=True)
class ScoredVideo:
    release: AnnotatedMatch
    projects_sha256: str
    match: MatchSettings
    sources: tuple[dict[str, str | float], ...]
    clips: tuple[ScoredClip, ...]
    chain_links: int
    chain_segments: int

    @property
    def starts_at_match_open(self) -> bool:
        for clip in self.clips:
            if clip.match_point_key is not None:
                score = clip.confirmed
                assert score is not None and score.before is not None
                opening = ScoreCount(
                    sets=(0, 0) if score.before.sets is not None else None
                )
                return bool(score.before == opening)
        return False

    @property
    def chain_continuous(self) -> bool:
        return (
            self.starts_at_match_open
            and self.chain_links > 0
            and self.chain_segments == 1
            and all(
                clip.score_status in ("confirmed", "not_point")
                and clip.point_identity_hold is None
                for clip in self.clips
            )
        )

    @property
    def reached_match_end(self) -> bool | None:
        counts = [
            clip.score_after for clip in self.clips if clip.score_after is not None
        ]
        return (
            any(match_over(self.match.rules, count) for count in counts)
            if counts
            else None
        )

    @property
    def match_complete(self) -> bool:
        return self.chain_continuous and self.reached_match_end is True


def _project_sources(clip: AnnotatedClip, sources: tuple[dict[str, str | float], ...]) -> None:
    by_camera = {source["camera_id"]: source for source in sources}
    if by_camera.keys() != set(clip.clip.camera_ids):
        raise ValueError(f"{clip.clip_id}: camera IDs disagree with match registration")
    for camera in clip.clip.cameras:
        saved = by_camera[camera["camera_id"]]
        raw_path, offset = camera.get("source_path"), camera.get("offset_sec")
        if (
            raw_path != saved["path"]
            or (type(offset) is not int and type(offset) is not float)
            or not isclose(
                offset,
                float(saved["offset_sec"]),
                rel_tol=0,
                abs_tol=TIME_TOLERANCE_SEC,
            )
        ):
            raise ValueError(
                f"{clip.clip_id}: source path or offset disagrees for {camera['camera_id']}"
            )


def _time_errors(clip: AnnotatedClip, project_clip: Clip) -> tuple[float, float]:
    start = abs(clip.global_start_sec - project_clip.start_sec)
    end = abs(clip.global_end_sec - project_clip.end_sec)
    if max(start, end) > TIME_TOLERANCE_SEC:
        raise ValueError(
            f"{clip.clip_id}: source time mismatch with saved rally interval "
            f"(start error {start:.12g} s, end error {end:.12g} s)"
        )
    return start, end


def _overlapping_events(
    clip: AnnotatedClip, start: float, end: float
) -> list[tuple[float, tuple[str, str | None, int | None]]]:
    return [
        (time, (event.kind, event.subtype, event.court_side))
        for event in clip.events
        if event.in_point
        and event.status == "certain"
        and event.kind != "unknown"
        and start <= (time := clip.global_start_sec + event.frame / clip.clip.fps) < end
    ]


def _same_source_point(left: AnnotatedClip, right: AnnotatedClip, start: float, end: float) -> bool:
    if (left.global_start_sec, left.global_end_sec) == (
        right.global_start_sec,
        right.global_end_sec,
    ):
        return True
    # Both samples can be rounded by half a frame during clip export.
    tolerance = 0.5 / left.clip.fps + 0.5 / right.clip.fps
    left_events = _overlapping_events(left, start, end)
    right_events = _overlapping_events(right, start, end)
    return any(
        left_label == right_label and abs(left_time - right_time) <= tolerance
        for left_time, left_label in left_events
        for right_time, right_label in right_events
    )


def _canonical_clips(
    timeline: list[Clip], annotated_clips: dict[str, AnnotatedClip]
) -> tuple[list[Clip], dict[str, str], dict[str, PointIdentityHold]]:
    representative: dict[str, str] = {}
    held: dict[str, PointIdentityHold] = {}
    confirmed: list[Clip] = []
    by_name = {clip.name: clip for clip in timeline}
    unique: list[Clip] = []
    for clip in timeline:
        score = clip.score
        if score is None or score.status != "confirmed":
            unique.append(clip)
            continue
        annotated_clip = annotated_clips[clip.name]
        matches: set[str] = set()
        same_before: set[str] = set()
        for previous in confirmed:
            source = annotated_clips[previous.name]
            start, end = (
                max(source.global_start_sec, annotated_clip.global_start_sec),
                min(source.global_end_sec, annotated_clip.global_end_sec),
            )
            if start >= end:
                continue
            canonical = representative[previous.name]
            if _same_source_point(source, annotated_clip, start, end):
                matches.add(canonical)
            elif previous.score is not None and previous.score.before == score.before:
                same_before.add(canonical)

        if len(matches) == 1:
            original = by_name[next(iter(matches))]
            assert original.score is not None
            if (score.before, score.server, score.winner) != (
                original.score.before,
                original.score.server,
                original.score.winner,
            ):
                raise ValueError(
                    f"{annotated_clip.clip_id}: duplicate point has conflicting confirmed scores"
                )
            representative[clip.name] = original.name
        elif matches or same_before:
            held[clip.name] = PointIdentityHold(
                "multiple_source_point_matches"
                if matches
                else "overlapping_same_score_without_shared_event",
                tuple(
                    sorted(annotated_clips[name].clip_id for name in (matches or same_before))
                ),
            )
            continue
        else:
            unique.append(clip)
            representative[clip.name] = clip.name
        confirmed.append(clip)
    return unique, representative, held


def _validate_chain(
    project_clips: list[Clip], match: MatchSettings, views: dict[str, dict[str, Any]]
) -> tuple[dict[str, ScoreCount], int, int]:
    after: dict[str, ScoreCount] = {}
    match_ended = False
    links = segments = 0
    for clip in project_clips:
        score = clip.score
        if score is None or score.status != "confirmed":
            continue
        if match_ended:
            raise ValueError(f"{clip.name}: confirmed point after match completion")
        view = views[clip.name]
        if (
            view["chain_broken"]
            or view["discontinuous"]
            or view["expected_server"] is not None
        ):
            raise ScoreChainMismatch(clip.name)
        assert score.before is not None and score.winner is not None
        current = advance_point(match.rules, score.before, score.winner)
        after[clip.name] = current
        match_ended = match_over(match.rules, current)
        if view["chain_available"]:
            links += 1
        else:
            segments += 1
    return after, links, segments


def read_evaluation_scores(
    release: AnnotatedMatch,
    layout: MatchLayout,
    resolver: PathResolver,
    *,
    annotation_sha256: str | None = None,
) -> tuple[ScoredVideo, str]:
    """Join the reconstruction timeline to the match's evaluation split and scores."""
    split_document, split_sha256 = read_match_splits(layout)
    assignments = split_document.assignments()
    clip_names = {
        clip.clip_id: layout.clip_name(clip.clip_id)
        for clip in release.clips
    }
    if set(clip_names.values()) != assignments.keys():
        raise ValueError("Evaluation splits disagree with the reconstructed clip inventory")
    evaluation_release = replace(release, clips=tuple(
        replace(clip, split=assignments[clip_names[clip.clip_id]]) for clip in release.clips
    ))
    return read_scores(
        evaluation_release, layout.root, resolver, annotation_sha256=annotation_sha256,
    ), split_sha256


def read_scores(
    release: AnnotatedMatch,
    match_directory: Path,
    resolver: PathResolver,
    *,
    annotation_sha256: str | None = None,
) -> ScoredVideo:
    layout = MatchLayout(resolver.validate(PathRole.DATA, match_directory))
    if release.dataset_id != layout.match_id or release.video_id != layout.match_id:
        raise ValueError("The reconstruction and score ledger must belong to the same match")
    project, digest = load_annotation(layout)
    if annotation_sha256 is not None and digest != sha256_value(
        annotation_sha256, "annotation_sha256"
    ):
        raise ValueError("Match annotation SHA-256 mismatch")
    match = project.match
    if match is None:
        raise ValueError(f"{layout.match_id}: missing match settings")
    timeline = sorted(
        (replace(clip, name=clip.clip_key) for clip in project.clips),
        key=lambda clip: (clip.start_sec, clip.end_sec, clip.name),
    )
    by_name = {layout.clip_name(clip.clip_id): clip for clip in release.clips}
    clip_names = {clip.name for clip in timeline}
    if clip_names != by_name.keys():
        raise ValueError(
            "Match clip IDs differ from the reconstruction "
            f"(missing={sorted(by_name.keys() - clip_names)}, extra={sorted(clip_names - by_name.keys())})"
        )

    sources: tuple[dict[str, str | float], ...] = tuple(
        {"camera_id": source.camera_id, "path": layout.relative(source.path), "offset_sec": source.offset_sec}
        for source in project.sources
    )
    time_errors = {}
    for clip in timeline:
        annotated_clip = by_name[clip.name]
        time_errors[clip.name] = _time_errors(annotated_clip, clip)
        _project_sources(annotated_clip, sources)

    unique, representative, held = _canonical_clips(timeline, by_name)
    views = score_views(replace(project, clips=unique))
    after, links, segments = _validate_chain(unique, match, views)
    scored = []
    for clip in timeline:
        original = representative.get(clip.name)
        hold = held.get(clip.name)
        match_key = None
        score_after = None
        if original is not None:
            annotated_clip = by_name[original]
            match_key = f"point@{annotated_clip.global_start_sec}-{annotated_clip.global_end_sec}"
            score_after = after[original]
        elif hold is not None:
            score = clip.score
            assert (
                score is not None
                and score.before is not None
                and score.winner is not None
            )
            score_after = advance_point(match.rules, score.before, score.winner)
        scored.append(
            ScoredClip(
                by_name[clip.name],
                clip.score,
                score_after,
                match_key,
                *time_errors[clip.name],
                point_identity_hold=hold,
            )
        )
    return ScoredVideo(release, digest, match, sources, tuple(scored), links, segments)
