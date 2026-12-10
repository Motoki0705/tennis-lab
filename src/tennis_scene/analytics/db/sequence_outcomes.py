"""Validate the persisted sequence and ledger used by an outcome GT store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Connection

from src.tennis_scene.analytics.db.statistics import _validate_sequence_projection
from src.tennis_scene.analytics.export import export_records
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import (
    ScoredClip,
    ScoredVideo,
    read_scores,
)
from src.tennis_scene.analytics.input_policy import match_scoring_rules
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.point_outcome.ground_truth import GroundTruth
from src.tennis_scene.analytics.sequence_outcomes import (
    FIRST_SERVER_A,
    SequenceOutcomeBinding,
    bind_sequence_outcome,
    opening_event,
)
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_scoring import ScoreCount


@dataclass(frozen=True)
class StoredSequence:
    ledger: ScoredVideo
    tables: Tables

    @property
    def run(self) -> Row:
        return self.tables["match_sequence_runs"][0]

    @property
    def scored_clips(self) -> dict[str, ScoredClip]:
        return {clip.annotated_clip.clip_id: clip for clip in self.ledger.clips}

    def bindings(self, gt: GroundTruth) -> dict[str, SequenceOutcomeBinding]:
        first = self.ledger.clips[0]
        anchor = opening_event(gt.points[first.annotated_clip.clip_id])
        opening = self.run["settings"].get("opening_evidence", {})
        opening_verified = (
            self.run["settings"].get("opening") == FIRST_SERVER_A
            and first.confirmed is not None
            and first.confirmed.before == ScoreCount()
            and first.confirmed.server == self.ledger.match.first_server
            and opening.get("end") in (-1, 1)
            and anchor is not None
            and opening.get("source_event_id") == anchor
            and any(
                event.source_event_id == anchor and event.court_side == opening["end"]
                for event in first.annotated_clip.events
            )
        )
        clips = {row["clip_id"]: row["id"] for row in self.tables["clips"]}
        projections = group_rows(self.tables["match_sequence_points"], "clip_id")
        events = {
            row["id"]: row["source_event_id"] for row in self.tables["ball_events"]
        }
        return {
            clip_id: bind_sequence_outcome(
                clip,
                gt.points[clip_id],
                projections.get(clips[clip_id], []),
                events,
                first_server=self.ledger.match.first_server,
                opening_verified=opening_verified,
                review_conflict=clip_id in gt.review_conflicts,
            )
            for clip_id, clip in self.scored_clips.items()
        }


def read_stored_sequence(
    connection: Connection,
    *,
    owner: int,
    ingest_run: int,
    manifest_sha256: str,
    match_directory: Path,
    annotation_sha256: str | None,
) -> StoredSequence:
    tables = export_records(
        connection,
        owner_team_id=owner,
        ingest_run_id=ingest_run,
        mode=ANNOTATED_SEQUENCE,
        include_metric_snapshots=False,
        include_outcome_gt=False,
    )
    _validate_sequence_projection(tables)
    [run] = tables["match_sequence_runs"]
    if (
        run["settings"].get("sequence_rules") != "bounded_single_point"
        or "comparison_estimator" in run["settings"]
    ):
        raise ValueError("Reviewed outcomes require the bounded_single_point ingest")
    match_directory = match_directory.resolve(strict=True)
    release = read_annotated_match(match_directory, manifest_sha256=manifest_sha256)
    provider = PathResolver(
        RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=match_directory.parent,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=PROJECT_ROOT,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
    )
    ledger = read_scores(
        release, match_directory.resolve(), provider, annotation_sha256=annotation_sha256
    )
    [match] = tables["match_contexts"]
    if ledger.match.rules != match_scoring_rules(match):
        raise ValueError(
            "The confirmed ledger disagrees with the stored sequence scoring rules"
        )
    expected = {
        c.clip_id: (c.clip.num_frames, c.clip.fps, c.global_start_sec, c.global_end_sec)
        for c in release.clips
    }
    actual = {
        row["clip_id"]: (
            row["num_frames"],
            row["fps"],
            row["global_start_sec"],
            row["global_end_sec"],
        )
        for row in tables["clips"]
    }
    if actual != expected:
        raise ValueError("The stored sequence timeline disagrees with the pinned match")
    return StoredSequence(ledger, tables)
