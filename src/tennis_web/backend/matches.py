"""Read match scopes and project persisted point and score facts."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from threading import Lock
from uuid import UUID

from sqlalchemy import Connection, Select, Text, cast, exists, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.tennis_scene.analytics.db.body_motion import read_body_motions
from src.tennis_scene.analytics.db.models import (
    MatchContext,
    MetricSnapshot,
    PublishedMatchSummary,
)
from src.tennis_scene.analytics.db.models import Point as StoredPoint
from src.tennis_scene.analytics.db.shot_pose import read_shot_pose_rows
from src.tennis_scene.analytics.db.statistics import (
    _fingerprint,
    read_statistics_tables,
    shot_pose_input_sha256,
    statistics_generation_matches,
)
from src.tennis_scene.analytics.facts.contracts import FactLedger
from src.tennis_scene.analytics.facts.reader import statistics_ledger
from src.tennis_scene.analytics.geometry import (
    contact_zone_version,
    geometry_bin_version,
)
from src.tennis_scene.analytics.input_policy import InputPolicy, match_scoring_rules
from src.tennis_scene.analytics.metrics import (
    MATCH_SEQUENCE_SOURCE,
    REVIEWED_SEQUENCE,
    TERMINAL_CAUSES_BY_SOURCE,
)
from src.tennis_scene.analytics.player_observations.court_ends import C16Documents
from src.tennis_scene.analytics.point_outcome.auto_score import available_score
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    POSITION_TABLE,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.serve_analysis import Serve, observe_serves
from src.tennis_scene.analytics.serve_conditions import SERVE_METRIC_AXES
from src.tennis_scene.analytics.shot_analysis import (
    SHOT_ANALYSIS_METRICS,
)
from src.tennis_scene.analytics.shot_outcomes import practical_zone
from src.tennis_scene.analytics.statistics import PracticalPopulation
from src.tennis_scene.analytics.statistics_attribution import (
    Row,
    Tables,
    group_rows,
    only_known,
)
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_inputs import (
    CanonicalPoint,
    Contact,
    StatisticsInput,
    align_practical_contacts,
    practical_input,
    shot_analysis_coverage,
    shot_geometry_by_event,
    statistics_input,
)
from src.tennis_scene.human_annotation.project import count_from_dict
from src.tennis_web.backend.access import has_media_consent, visible_match
from src.tennis_web.backend.match_list import (
    input_fingerprints,
    input_revision,
    projection_is_current,
    projection_version,
)
from src.tennis_web.backend.media import MediaFiles
from src.tennis_web.backend.motion import (
    player_sides,
    point_end,
    point_motion,
    shot_motions,
)
from src.tennis_web.backend.player_names import (
    display_name,
    read_display_names,
    read_summary_display_names,
    summary_with_display_names,
)
from src.tennis_web.backend.positioning import position_page, zone_populations
from src.tennis_web.backend.public_ids import stored_id
from src.tennis_web.backend.schemas import (
    EstimationMode,
    EstimationSource,
    Game,
    LostCounts,
    MatchCoverage,
    MatchDetail,
    MatchDetailView,
    MatchFormat,
    MatchResult,
    MatchSource,
    MatchSummary,
    MetricCell,
    MetricDefinition,
    MetricEvidence,
    Point,
    PointDetail,
    PointEnding,
    PointEndings,
    PointMedia,
    PointMotion,
    PointScore,
    PointServer,
    PointWinner,
    PositionPage,
    PositionQuery,
    ServeAnalysis,
    ShotAnalysisCoverage,
    ShotMotionQuery,
    ShotMotionSet,
    ShotPage,
    ShotPoseDetail,
    ShotPosePage,
    ShotPoseQuery,
    ShotQuery,
    SideCounts,
    SideEstimatedInputBreakdown,
    SidePracticalMetricEvidence,
    TerminalCause,
    TerminalCauseEvidence,
    ZonePopulation,
)
from src.tennis_web.backend.serves import serve_row
from src.tennis_web.backend.shot_pose import (
    CourtEnds,
    court_ends,
    shot_pose_detail,
    shot_pose_page,
    unavailable_reason,
)
from src.tennis_web.backend.shots import ShotProjection, sequence_fact
from src.tennis_web.backend.snapshots import (
    SavedGeneration,
    metric_cells,
    metric_definitions,
    read_generation,
    strict_snapshot,
)
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import (
    CountPair,
    ScoreCount,
    Side,
    game_ended,
    game_rule,
    match_over,
    other_side,
)

_CONFIRMED_CAUSE_ROUTES = frozenset(
    {
        ConfirmationRoute.REVIEWED_TERMINAL,
        ConfirmationRoute.GT_TERMINAL,
        ConfirmationRoute.REVIEWED_DF,
        ConfirmationRoute.NET_STOP,
        ConfirmationRoute.NET_DOUBLE_FAULT,
    }
)
_VIEW_METRIC_IDS = {
    MatchDetailView.SHOTS: SHOT_ANALYSIS_METRICS,
    MatchDetailView.SERVES: SERVE_METRIC_AXES.keys(),
    MatchDetailView.POSITIONS: {POSITION_METRIC},
}
_OVERVIEW_PLAYER_BREAKDOWNS = {"point.terminal_cause_count", "shot.type_share"}
_MEDIA_VIEWS = {
    MatchDetailView.FULL,
    MatchDetailView.SERVES,
    MatchDetailView.POSITIONS,
    MatchDetailView.POINTS,
}
_SHOT_VIEWS = {
    MatchDetailView.FULL,
    MatchDetailView.COURT,
    MatchDetailView.POSITIONS,
    MatchDetailView.POINTS,
}
_STARTED_AT = func.pg_postmaster_start_time().label("db_started_at")
_VISIBILITY = cast(func.pg_current_snapshot(), Text).label("db_visibility")
_SNAPSHOT_SQL = select(_STARTED_AT, _VISIBILITY)
_Snapshot = tuple[datetime, str]


class MetricsStaleError(Exception):
    """Saved statistics no longer match the current analytics input rows."""


class MatchListUnavailableError(Exception):
    """An authorized match requires initial publication of its list projection."""


def _visibility_snapshot(connection: Connection) -> _Snapshot:
    start, visibility = connection.execute(_SNAPSHOT_SQL).one()
    return start, visibility


class MatchListReads:
    """Memoize compact revision checks for one visibility snapshot."""

    def __init__(self, c16_documents: C16Documents) -> None:
        self._version = projection_version(c16_documents.keys())
        self._snapshot: _Snapshot | None = None
        self._current: dict[int, bool] = {}
        self._lock = Lock()

    def is_current(
        self, connection: Connection, snapshot: _Snapshot, match: Row, mode: str,
    ) -> bool:
        match_id = match["id"]
        with self._lock:
            if self._snapshot != snapshot:
                self._snapshot = snapshot
                self._current.clear()
            known = self._current.get(match_id)
        if known is not None:
            return known
        current: bool = projection_is_current(connection, match, mode, self._version)
        with self._lock:
            if self._snapshot == snapshot and len(self._current) < 1024:
                self._current[match_id] = current
        return current


class MatchReads:
    """Process-local analytics for the reader's read-only REPEATABLE READ snapshot."""

    def __init__(self, c16_documents: C16Documents) -> None:
        self._c16_documents = c16_documents
        self._entries: OrderedDict[
            tuple[_Snapshot, int, int, EstimationMode], Future[_MatchInputs]
        ] = OrderedDict()
        self._lock = Lock()

    def read(
        self, connection: Connection, match: Row, estimation_mode: EstimationMode = EstimationMode.BEST_ESTIMATE,
    ) -> _MatchInputs:
        # Fresh authorization happens before this call. A different MVCC snapshot
        # can see input edits even when the latest saved generation ID is unchanged.
        key = (_visibility_snapshot(connection), match["owner_team_id"], match["id"], estimation_mode)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = self._entries[key] = Future()
                if len(self._entries) > 4:
                    self._entries.popitem(last=False)
                leader = True
            else:
                self._entries.move_to_end(key)
                leader = False
        if not leader:
            return entry.result()
        try:
            inputs = _read_match_inputs(connection, match, self._c16_documents, estimation_mode)
        except BaseException as error:
            entry.set_exception(error)
            with self._lock:
                if self._entries.get(key) is entry:
                    del self._entries[key]
            raise
        entry.set_result(inputs)
        return inputs


def _matches_with_metrics() -> Select[tuple[MatchContext]]:
    has_snapshots = exists().where(
        MetricSnapshot.match_context_id == MatchContext.id,
        MetricSnapshot.owner_team_id == MatchContext.owner_team_id,
        strict_snapshot(),
    )
    return select(MatchContext).where(
        MatchContext.sport_type == "soft_tennis",
        has_snapshots,
    )


def _published_matches(account_id: UUID) -> Select[tuple[MatchContext]]:
    return _matches_with_metrics().where(visible_match(account_id))


def _match_title(dataset_id: str, video_id: str) -> str:
    return video_id if dataset_id == video_id else f"{dataset_id} / {video_id}"


def list_matches(
    connection: Connection, account_id: UUID, reads: MatchListReads
) -> list[MatchSummary]:
    published = PublishedMatchSummary.__table__
    statement = (
        _published_matches(account_id)
        .with_only_columns(
            MatchContext.id, MatchContext.owner_team_id, MatchContext.ingest_run_id,
            MatchContext.dataset_id, MatchContext.video_id,
            published.c.input_revision, published.c.input_fingerprints,
            published.c.outcome_gt_sha256, published.c.summary,
            _STARTED_AT, _VISIBILITY,
        )
        .outerjoin(published, (
            (published.c.match_context_id == MatchContext.id)
            & (published.c.owner_team_id == MatchContext.owner_team_id)
        ))
        .order_by(MatchContext.id)
    )
    rows = connection.execute(statement).mappings().all()
    if not rows:
        return []
    snapshot = (rows[0]["db_started_at"], rows[0]["db_visibility"])
    summaries: list[tuple[Row, MatchSummary]] = []
    for row in rows:
        match = dict(row)
        if row["summary"] is None:
            raise MatchListUnavailableError(
                f"Publish the match list summary for match {row['id']} (publish-match-list)"
            )
        summary: MatchSummary = MatchSummary.model_validate(row["summary"])
        if not reads.is_current(connection, snapshot, match, summary.source.input_policy):
            summary = summary.model_copy(update={
                "title": _match_title(row["dataset_id"], row["video_id"]),
                "metrics_status": "stale",
            })
        summaries.append((match, summary))
    names = read_summary_display_names(connection, [
        (match["owner_team_id"], match["id"]) for match, summary in summaries if summary.players
    ])
    return [summary_with_display_names(summary, names.get(match["id"], {})) for match, summary in summaries]


def publish_match_list(
    connection: Connection, c16_documents: C16Documents, match_id: int | None,
) -> list[int]:
    statement = _matches_with_metrics().order_by(MatchContext.id)
    if match_id is not None:
        statement = statement.where(MatchContext.id == match_id)
    matches = connection.execute(statement).mappings().all()
    if match_id is not None and not matches:
        raise ValueError(f"Match {match_id} has no published statistics")
    version = projection_version(c16_documents.keys())
    summaries = []
    for row in matches:
        match = dict(row)
        inputs = _read_match_inputs(connection, match, c16_documents, EstimationMode.STRICT)
        summary = summary_with_display_names(inputs.projection.summary, {})
        gt = inputs.generation.policy.outcome_gt
        gt_sha256 = gt.gt_sha256 if gt is not None else None
        revision = input_revision(
            connection, match, summary.source.input_policy, gt_sha256, version,
        )
        fingerprints = input_fingerprints(
            connection, match, summary.source.input_policy, gt_sha256, revision["tables"].keys(),
        )
        values = {
            "owner_team_id": row["owner_team_id"],
            "input_revision": revision,
            "input_fingerprints": fingerprints,
            "outcome_gt_sha256": gt_sha256,
            "summary": summary.model_dump(mode="json"),
        }
        connection.execute(
            pg_insert(PublishedMatchSummary)
            .values(match_context_id=row["id"], **values)
            .on_conflict_do_update(index_elements=[PublishedMatchSummary.match_context_id], set_=values)
        )
        summaries.append(row["id"])
    return summaries


def _visible_published_match(
    connection: Connection, account_id: UUID, match_id: int
) -> Row | None:
    match = (
        connection.execute(
            _published_matches(account_id).where(MatchContext.id == match_id)
        )
        .mappings()
        .one_or_none()
    )
    return dict(match) if match is not None else None


def get_match(
    connection: Connection,
    account_id: UUID,
    match_id: int,
    reads: MatchReads,
    *,
    estimation_mode: EstimationMode,
    media_files: MediaFiles | None = None,
    view: MatchDetailView = MatchDetailView.FULL,
) -> MatchDetail | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    inputs = reads.read(connection, match, estimation_mode)
    inputs.require_current()
    data = inputs.projection
    include_media = view in _MEDIA_VIEWS and has_media_consent(connection, account_id, match_id)
    points = [
        inputs.present_point(row.point, canonical, include_media, media_files, view in _SHOT_VIEWS)
        for row, (_, canonical) in zip(data.point_rows, inputs.visible_points, strict=True)
    ]
    metrics = inputs.view_metrics(view)
    metric_ids = {cell.metric_id for cell in metrics}
    return MatchDetail(
        **data.summary.model_dump(),
        best_estimate_available=inputs.generation.best_estimate_available,
        metric_definitions=inputs.definitions if view == MatchDetailView.FULL else [
            definition for definition in inputs.definitions if definition.id in metric_ids
        ],
        metrics=metrics,
        games=data.games,
        point_endings=inputs.point_endings,
        points=points,
    )


def get_match_summary(
    connection: Connection, account_id: UUID, match_id: int, reads: MatchReads, estimation_mode: EstimationMode,
) -> MatchSummary | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    inputs = reads.read(connection, match, estimation_mode)
    inputs.require_current()
    return inputs.projection.summary


def get_point(
    connection: Connection,
    account_id: UUID,
    match_id: int,
    point_id: str,
    reads: MatchReads,
    *,
    estimation_mode: EstimationMode,
    require_media: bool = False,
    media_files: MediaFiles | None = None,
) -> PointDetail | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    include_media = has_media_consent(connection, account_id, match_id)
    if require_media and not include_media:
        return None

    inputs = reads.read(connection, match, estimation_mode)
    for index, point in inputs.visible_points:
        if _point_id(point) == point_id:
            inputs.require_current()
            projected = _project_point(
                point, index, inputs.shots, inputs.gt_version,
                _point_media(point, match_id, inputs.shots, include_media, media_files),
            ).point
            return PointDetail(**projected.model_dump(), source=inputs.source)
    return None


def can_stream_point(
    connection: Connection, account_id: UUID, match_id: int, point_id: int
) -> bool:
    in_match = exists().where(
        StoredPoint.id == point_id,
        StoredPoint.match_context_id == MatchContext.id,
        StoredPoint.owner_team_id == MatchContext.owner_team_id,
    )
    authorized = (
        _published_matches(account_id)
        .with_only_columns(MatchContext.id)
        .where(MatchContext.id == match_id, in_match)
    )
    return connection.scalar(authorized) is not None and has_media_consent(
        connection, account_id, match_id
    )


def get_positions(
    connection: Connection, account_id: UUID, match_id: int, query: PositionQuery,
    reads: MatchReads,
) -> PositionPage | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    inputs = reads.read(connection, match, query.estimation_mode)
    inputs.require_current()
    page: PositionPage = position_page(
        inputs.tables, inputs.actual_policy.mode, query,
        generation=inputs.generation.id, source=inputs.source, names=inputs.display_names,
        populations=inputs.zone_populations,
    )
    return page


def _shot_pose_inputs(
    connection: Connection, account_id: UUID, match_id: int, reads: MatchReads,
    estimation_mode: EstimationMode,
) -> _MatchInputs | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    inputs = reads.read(connection, match, estimation_mode)
    inputs.require_current()
    return inputs


def _shot_pose_ends(inputs: _MatchInputs) -> CourtEnds:
    return court_ends(
        inputs.shots, {contact.id: contact for contact in inputs.data.contacts},
        {event["id"]: event for event in inputs.tables["ball_events"]},
    )


def get_shot_poses(
    connection: Connection, account_id: UUID, match_id: int, query: ShotPoseQuery, reads: MatchReads,
) -> ShotPosePage | None:
    inputs = _shot_pose_inputs(connection, account_id, match_id, reads, query.estimation_mode)
    if inputs is None:
        return None
    rows = (
        read_shot_pose_rows(connection, inputs.match, inputs.shot_pose_input)
        if inputs.actual_policy.mode == REVIEWED_SEQUENCE else []
    )
    page: ShotPosePage = shot_pose_page(
        rows, {row["id"]: row for row in inputs.tables["clips"]}, inputs.actual_policy.mode, query,
        generation=inputs.generation.id, source=inputs.source, names=inputs.display_names,
        ends=_shot_pose_ends(inputs), geometries=shot_geometry_by_event(inputs.tables),
    )
    return page


def get_shot_pose(
    connection: Connection, account_id: UUID, match_id: int, shot: str, reads: MatchReads,
    estimation_mode: EstimationMode,
) -> ShotPoseDetail | None:
    event_id = stored_id("s", shot)
    if event_id is None:
        return None
    inputs = _shot_pose_inputs(connection, account_id, match_id, reads, estimation_mode)
    if inputs is None or inputs.actual_policy.mode != REVIEWED_SEQUENCE:
        return None
    rows = read_shot_pose_rows(
        connection, inputs.match, inputs.shot_pose_input, ball_event_ids=[event_id], include_skeleton=True,
    )
    if not rows:
        return None
    [row] = rows
    clip = next(clip for clip in inputs.tables["clips"] if clip["id"] == row["clip_id"])
    detail: ShotPoseDetail = shot_pose_detail(
        row, clip, generation=inputs.generation.id, source=inputs.source, names=inputs.display_names,
        ends=_shot_pose_ends(inputs), geometries=shot_geometry_by_event(inputs.tables),
    )
    return detail


def get_point_motion(
    connection: Connection, account_id: UUID, match_id: int, point_id: str, reads: MatchReads,
    estimation_mode: EstimationMode,
) -> PointMotion | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    inputs = reads.read(connection, match, estimation_mode)
    point = next((point for _, point in inputs.visible_points if _point_id(point) == point_id), None)
    if point is None:
        return None
    inputs.require_current()
    bounds = (point.local[0].row["start_frame"], point.local[0].row["end_frame"]) if point.local else (None, None)
    motion: PointMotion = point_motion(
        point_id, inputs.shots.clips[point.clip_id], bounds,
        read_body_motions(connection, inputs.match, [point.clip_id]).get(point.clip_id),
        [row for row in inputs.tables["player_identity_maps"] if row["clip_id"] == point.clip_id],
        point_end(inputs.shots, point), generation=inputs.generation.id, source=inputs.source,
        names=inputs.display_names, sides=player_sides(inputs.shots),
    )
    return motion


def get_shot_motions(
    connection: Connection, account_id: UUID, match_id: int, query: ShotMotionQuery, reads: MatchReads,
) -> ShotMotionSet | None:
    inputs = _shot_pose_inputs(connection, account_id, match_id, reads, query.estimation_mode)
    if inputs is None:
        return None
    mode = inputs.actual_policy.mode
    saved = read_shot_pose_rows(connection, inputs.match, inputs.shot_pose_input) if mode == REVIEWED_SEQUENCE else []
    rows = [row for row in saved if row["player_id"] == query.player_id and row["stroke"] == query.stroke]
    motions: ShotMotionSet = shot_motions(
        rows, inputs.shots.clips,
        read_body_motions(connection, inputs.match, {row["clip_id"] for row in rows}),
        group_rows(inputs.tables["player_identity_maps"], "clip_id"), shot_geometry_by_event(inputs.tables),
        _shot_pose_ends(inputs), player_id=query.player_id, stroke=query.stroke,
        unavailable=unavailable_reason(mode, saved), generation=inputs.generation.id, source=inputs.source,
    )
    return motions


def get_serves(
    connection: Connection,
    account_id: UUID,
    match_id: int,
    reads: MatchReads,
    estimation_mode: EstimationMode,
) -> ServeAnalysis | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    inputs = reads.read(connection, match, estimation_mode)
    inputs.require_current()
    return inputs.serve_analysis


def _serve_key(serve: Serve) -> tuple[str, tuple[int, ...]]:
    attempts = tuple(sorted(row["id"] for row in serve.attempts))
    return ("attempt", attempts) if attempts else ("event", serve.event_ids)


def get_shots(
    connection: Connection,
    account_id: UUID,
    match_id: int,
    query: ShotQuery,
    reads: MatchReads,
) -> ShotPage | None:
    match = _visible_published_match(connection, account_id, match_id)
    if match is None:
        return None
    inputs = reads.read(connection, match, query.estimation_mode)
    inputs.require_current()
    selected = list(inputs.shot_candidates)
    if any(value is not None for value in (query.stroke, query.zone, query.side, query.player_id)):
        selected = [
            (shot, strict) for shot, strict in selected
            if (practical := inputs.practical_contacts.get(shot.id)) is not None
            and practical.analysis_exclusion is None
            and (query.stroke is None or practical.stroke == query.stroke)
            and (query.zone is None or practical_zone(practical, inputs.practical_data.reading)[0] == query.zone)
            and (query.side is None or practical.team == query.side)
            and (query.player_id is None or practical.player == query.player_id)
        ]
    links = {
        shot.id: (index, _point_id(point))
        for _, point in inputs.visible_points
        for index, shot in enumerate(
            (shot for shot in point.shots if shot.exclusion is None), 1
        )
    }
    return ShotPage(
        source=inputs.source,
        generation=inputs.generation.id,
        zone_version=contact_zone_version(geometry_bin_version(inputs.tables["shot_geometry_features"])),
        shots=[
            inputs.shots.analysis_shot(shot, *links.get(shot.id, (index, None)), strict_candidate=strict)
            for index, (shot, strict) in enumerate(
                selected[query.offset : query.offset + query.limit], query.offset + 1
            )
        ],
        total=len(selected),
        offset=query.offset,
        limit=query.limit,
        coverage=inputs.shot_coverage,
    )


@dataclass(frozen=True)
class _MatchInputs:
    match: Row
    generation: SavedGeneration
    tables: Tables
    actual_policy: InputPolicy
    c16_documents: C16Documents
    display_names: dict[str, str]
    source: EstimationSource

    @cached_property
    def gt_version(self) -> int | None:
        version: int | None = only_known(
            row["gt_version"] for row in self.tables.get("point_outcome_gt_releases", ())
        )
        return version

    @cached_property
    def metrics_current(self) -> bool:
        generation = self.generation
        confirmations = [row["filters"].get("confirmation_evidence", {}) for row in generation.snapshots]
        if not all("practical_estimate" in item for item in confirmations):
            return False
        digest = generation.fact_policy.sha256 if generation.fact_policy is not None else None
        # v19 was the last strict-only Web format. Match that exact version,
        # including the pinned fact policy, without accepting every historical format.
        if not generation.policy.best_estimate and all("estimation_mode" not in item for item in confirmations):
            expected: str = _fingerprint(
                self.tables, self.actual_policy, version="analytics_statistics.v19", fact_policy_sha256=digest,
            )
            legacy_current: bool = self.actual_policy == generation.policy and generation.id == expected
            return legacy_current
        current: bool = statistics_generation_matches(
            self.tables, self.actual_policy, generation.policy, generation.id, require_current_version=True,
            fact_policy_sha256=digest,
        )
        return current

    def require_current(self) -> None:
        if not self.metrics_current:
            raise MetricsStaleError(f"Match {self.match['id']} inputs have changed")

    @cached_property
    def ledger(self) -> FactLedger:
        ledger: FactLedger = statistics_ledger(self.tables, self.actual_policy)
        return ledger

    @cached_property
    def data(self) -> StatisticsInput:
        return statistics_input(self.tables, input_policy=self.actual_policy, ledger=self.ledger)

    @cached_property
    def zone_populations(self) -> dict[int, ZonePopulation]:
        if not self.actual_policy.best_estimate or not (rows := self.tables.get(POSITION_TABLE)):
            return {}
        populations: dict[int, ZonePopulation] = zone_populations(rows, self.data)
        return populations

    @cached_property
    def shot_pose_input(self) -> str:
        digest: str = shot_pose_input_sha256(self.tables, self.actual_policy)
        return digest

    @cached_property
    def practical_data(self) -> StatisticsInput:
        return practical_input(self.tables, self.ledger, self.actual_policy, self.generation.fact_policy)

    @cached_property
    def practical_contacts(self) -> dict[int, Contact]:
        contacts: dict[int, Contact] = align_practical_contacts(
            self.data.contacts, self.practical_data.contacts,
        )
        return contacts

    @cached_property
    def shot_candidates(self) -> tuple[tuple[Contact, bool], ...]:
        strict = {row.id: row for row in self.data.contacts if row.analysis_exclusion is None}
        rows = [(row, True) for row in strict.values()]
        rows.extend((row, False) for key, row in self.practical_contacts.items()
                    if key not in strict and row.analysis_exclusion is None)
        return tuple(sorted(rows, key=lambda item: item[0].id))

    @cached_property
    def visible_points(self) -> list[tuple[int, CanonicalPoint]]:
        return list(_visible_points(self.data.points, self.actual_policy))

    @cached_property
    def shots(self) -> ShotProjection:
        return ShotProjection(
            self.tables, self.c16_documents, display_names=self.display_names,
            practical_reading=self.practical_data.reading, practical_contacts=self.practical_contacts,
        )

    @cached_property
    def shot_coverage(self) -> ShotAnalysisCoverage:
        coverage: ShotAnalysisCoverage = ShotAnalysisCoverage.model_validate(
            shot_analysis_coverage(self.data.contacts)
        )
        return coverage

    @cached_property
    def metrics(self) -> list[MetricCell]:
        cells: list[MetricCell] = metric_cells(self.generation)
        return cells

    @cached_property
    def definitions(self) -> list[MetricDefinition]:
        definitions: list[MetricDefinition] = metric_definitions(self.generation)
        return definitions

    def view_metrics(self, view: MatchDetailView) -> list[MetricCell]:
        if view == MatchDetailView.FULL:
            return self.metrics
        if view == MatchDetailView.OVERVIEW:
            return [
                cell for cell in self.metrics
                if (cell.side is not None and cell.condition is None)
                or (cell.player_id is not None and (
                    cell.condition is None or cell.metric_id in _OVERVIEW_PLAYER_BREAKDOWNS
                ))
            ]
        if view == MatchDetailView.COURT:
            return [
                cell for cell in self.metrics if cell.metric_id.startswith("conditional.")
                and (cell.side is not None or cell.player_id is not None)
            ]
        ids = _VIEW_METRIC_IDS.get(view, ())
        return [cell for cell in self.metrics if cell.metric_id in ids] if ids else []

    @cached_property
    def projection(self) -> _MatchProjection:
        return _project_match(self)

    @cached_property
    def point_endings(self) -> PointEndings:
        return _point_endings(self.projection.point_rows, self.metrics)

    @cached_property
    def serve_analysis(self) -> ServeAnalysis:
        population = PracticalPopulation.of_match(self.tables, self.practical_data, self.actual_policy)
        first_serves = population.first_serves()
        strict = tuple(observe_serves(self.tables, self.data))
        practical = {_serve_key(serve): serve for serve in population.serves}
        rows = [(serve, practical.pop(_serve_key(serve), None), True) for serve in strict]
        rows.extend((serve, serve, False) for serve in practical.values())
        return ServeAnalysis(
            source=self.source,
            match_id=f"m-{self.match['id']}",
            generation=self.generation.id,
            serves=[
                serve_row(
                    serve, _point_id(serve.point) if serve.point is not None else None,
                    index, self.shots, first_serves=first_serves, practical=adopted,
                    strict_candidate=strict_candidate,
                )
                for index, (serve, adopted, strict_candidate) in enumerate(rows, 1)
            ],
            metrics=self.view_metrics(MatchDetailView.SERVES),
        )

    def present_point(
        self, point: Point, canonical: CanonicalPoint, include_media: bool,
        media_files: MediaFiles | None, include_shots: bool,
    ) -> Point:
        updates: dict[str, object] = {}
        if include_media:
            # Consent and file availability belong to the request, not the cache.
            updates["media"] = _point_media(canonical, self.match["id"], self.shots, True, media_files)
        if not include_shots:
            updates["shots"] = []
        return point.model_copy(update=updates) if updates else point


def _read_match_inputs(
    connection: Connection, match: Row, c16_documents: C16Documents, estimation_mode: EstimationMode,
) -> _MatchInputs:
    generation = read_generation(connection, match, estimation_mode)
    policy = generation.policy
    tables, actual_policy = read_statistics_tables(
        connection,
        match["id"],
        match["owner_team_id"],
        policy.mode,
        dict(policy.sources),
        policy.outcome_gt,
        geometry_line_call_reference=policy.geometry_line_call_reference,
        best_estimate=policy.best_estimate,
        comparison_estimator=generation.comparison_estimator,
    )
    names = read_display_names(connection, match["owner_team_id"], tables["player_identity_maps"])
    source = EstimationSource(
        estimation_mode=EstimationMode(policy.estimation_mode),
        fallback_reason="best_estimate_unavailable"
        if estimation_mode == EstimationMode.BEST_ESTIMATE and not generation.best_estimate_available
        else None,
    )
    return _MatchInputs(match, generation, tables, actual_policy, c16_documents, names, source)


@dataclass(frozen=True)
class _MatchProjection:
    summary: MatchSummary
    games: list[Game]
    point_rows: list[_PointProjection]


def _project_match(inputs: _MatchInputs) -> _MatchProjection:
    match = inputs.match
    generation, tables = inputs.generation, inputs.tables
    projected_shots = inputs.shots
    rules = match_scoring_rules(match)
    gt_version = inputs.gt_version
    point_rows = [
        _project_point(
            point, index, projected_shots, gt_version,
            PointMedia(video_available=False, clip_id=None),
        )
        for index, point in inputs.visible_points
    ]
    points = [row.point for row in point_rows]
    games, result = _games(point_rows, rules)
    shots = [shot for point in points for shot in point.shots]
    ingest = tables["ingest_runs"][0]
    unresolved = sum(not point.local and bool(point.sequence_point_ids) for point in inputs.data.points)
    summary = MatchSummary(
        id=f"m-{match['id']}",
        title=_match_title(match["dataset_id"], match["video_id"]),
        played_on=None,
        imported_at=match["created_at"],
        venue=None,
        sport="soft_tennis",
        format=MatchFormat(
            kind="doubles", games_to_play=match["rules_json"].get("match_games")
        ),
        sides=(projected_shots.side("A"), projected_shots.side("B")),
        players=list(projected_shots.players.values()),
        pairs=list(projected_shots.pairs.values()),
        result=result,
        coverage=MatchCoverage(
            points_total=len(points),
            points_with_winner=sum(point.winner is not None for point in points),
            points_with_confirmed_winner=sum(
                point.winner is not None and point.winner.status == "confirmed"
                for point in points
            ),
            unresolved_point_candidates=unresolved,
            shots_total=len(shots),
            shots_with_landing=sum(shot.landing is not None for shot in shots),
        ),
        source=MatchSource.model_validate(
            {
                "input_policy": generation.policy.mode,
                **inputs.source.model_dump(),
                "release": ingest["dataset_id"],
                "manifest_sha256": ingest["match_manifest_sha256"],
                "generation": generation.id,
                "definition_version": only_known(
                    row["definition_version"] for row in generation.snapshots
                ),
                "generated_at": generation.generated_at,
            }
        ),
        metrics_status="current" if inputs.metrics_current else "stale",
        is_demo=False,
    )
    return _MatchProjection(summary, games, point_rows)


def _score(point: CanonicalPoint, when: str) -> ScoreCount | None:
    column = f"score_{when}_json"
    return only_known(
        count_from_dict(view.row[column])
        for view in point.local
        if view.row[column] is not None
        and (
            available_score(view.row)
            or view.row["score_source"] == MATCH_SEQUENCE_SOURCE
        )
    )


def _counts(pair: CountPair) -> SideCounts:
    return SideCounts(A=pair[0], B=pair[1])


@dataclass(frozen=True)
class _PointProjection:
    point: Point
    games_before: CountPair | None
    games_at_close: CountPair | None
    score_confirmed: bool
    confirmed_loss: tuple[TerminalCause, Side] | None


def _visible_points(
    points: Iterable[CanonicalPoint], policy: InputPolicy
) -> Iterator[tuple[int, CanonicalPoint]]:
    return enumerate(
        (point for point in points if point.local or policy.mode == REVIEWED_SEQUENCE),
        1,
    )


def _point_id(point: CanonicalPoint) -> str:
    return f"p-{point.id}" if point.local else f"held-clip-{point.clip_id}"


def _point_media(
    point: CanonicalPoint,
    match_id: int,
    projection: ShotProjection,
    include_media: bool,
    media_files: MediaFiles | None,
) -> PointMedia:
    if not include_media:
        return PointMedia(video_available=False, clip_id=None)
    clip = point.local[0].clip if point.local else projection.clips[point.clip_id]
    available = media_files is not None and media_files.file(match_id, _point_id(point)) is not None
    return PointMedia(video_available=available, clip_id=clip["clip_id"])


def _project_point(
    point: CanonicalPoint,
    index: int,
    projection: ShotProjection,
    gt_version: int | None,
    media: PointMedia,
) -> _PointProjection:
    if not point.local:
        return _PointProjection(
            Point(
                id=_point_id(point), index=index, game_index=None,
                score_before=None, score_after=None, server=None, winner=None,
                winner_hold_reason=point.score_hold_reason, terminal_cause="unknown",
                terminal_cause_evidence=None, terminal_cause_hold_reason=point.reason,
                rally_length=None, duration_sec=None, shots=[],
                media=media,
            ),
            None, None, False, None,
        )
    root = point.local[0]
    row = root.row
    before, after = _score(point, "before"), _score(point, "after")
    inferred_sequence = point.sequence is not None and SEQUENCE_BINDING not in row["evidence_json"]
    if inferred_sequence:
        # Analytics uses physical end labels in some sequence populations. The
        # Web scoreboard uses the separately persisted logical scoring teams.
        server = only_known(view.row["server_team"] for view in point.local)
        winner = only_known(view.row["winner_team"] for view in point.local)
        if point.selected is not None:
            games_before = before.games if before is not None else None
            closed = after.games if after is not None and point.selected.transition["facts"]["game_boundary"] else None
        else:
            games_before = _sequence_games(point, "before")
            closed = (
                _sequence_games(point, "after")
                if sequence_fact(point.sequence, "game_boundary") is True
                else None
            )
    else:
        server, winner = point.server, point.winner
        games_before = before.games if before is not None else None
        closed = (
            after.games
            if before is not None and after is not None and game_ended(before, after)
            else None
        )
    confirmed = not inferred_sequence and any(
        view.confirmed_outcome and view.winner == winner for view in point.local
    )
    player, player_hold = point.server_identity
    ordered_shots = (shot for shot in point.shots if shot.exclusion is None)
    start, end = row["start_frame"], row["end_frame"]
    observed_cause = only_known(view.cause for view in point.local)
    cause: TerminalCause = observed_cause if observed_cause is not None else "unknown"
    point_winner = (
        PointWinner(
            side=winner, status="confirmed" if confirmed else "estimated",
            source="projects_json" if confirmed else "inferred",
        )
        if winner is not None
        else None
    )
    return _PointProjection(
        Point(
            id=_point_id(point),
            index=index,
            game_index=sum(games_before) if games_before is not None else None,
            score_before=PointScore(
                games=_counts(before.games), points=_counts(before.points)
            )
            if before is not None
            else None,
            score_after=PointScore(games=_counts(after.games), points=_counts(after.points))
            if after is not None else None,
            server=PointServer(
                side=server, player_id=player,
                display_name=display_name(projection.display_names, player),
                player_hold_reason=player_hold,
            )
            if server is not None
            else None,
            winner=point_winner,
            winner_hold_reason=point.score_hold_reason if point_winner is None else None,
            terminal_cause=cause,
            terminal_cause_evidence=_terminal_evidence(point, cause, gt_version),
            terminal_cause_hold_reason=only_known(view.cause_unknown_reason for view in point.local)
            if cause == "unknown" else None,
            rally_length=len(point.rally_contact_ids)
            if point.rally_contact_ids is not None
            else None,
            duration_sec=(end - start) / root.clip["fps"]
            if start is not None and end is not None
            else None,
            media=media,
            shots=[
                projection.shot(shot, order)
                for order, shot in enumerate(ordered_shots, 1)
            ],
        ),
        games_before,
        closed,
        row["score_status"] == "confirmed",
        _confirmed_loss(point, point_winner, cause),
    )


def _terminal_evidence(
    point: CanonicalPoint, cause: TerminalCause, gt_version: int | None,
) -> TerminalCauseEvidence | None:
    views = [view for view in point.local if view.cause == cause]
    source = only_known(view.cause_source for view in views)
    if source is None:
        return None
    ref = only_known(view.outcome_gt for view in views) if source == "outcome_gt" else None
    return TerminalCauseEvidence(
        source=source,
        gt_version=gt_version if ref is not None else None,
        review_kind=ref.source_kind if ref is not None else None,
        confidence=ref.confidence if ref is not None else None,
    )


def _confirmed_loss(
    point: CanonicalPoint,
    winner: PointWinner | None,
    cause: TerminalCause,
) -> tuple[TerminalCause, Side] | None:
    if (
        point.key is None
        or point.reason == "point_identity_unknown"
        or winner is None
        or winner.status != "confirmed"
        or cause == "unknown"
    ):
        return None
    if not any(
        view.cause == cause
        and view.cause_route in _CONFIRMED_CAUSE_ROUTES
        and (
            view.cause_route != ConfirmationRoute.GT_TERMINAL
            or (view.outcome_gt is not None and view.outcome_gt.confidence == "high")
        )
        for view in point.local
    ):
        return None
    return cause, other_side(winner.side)


def _point_endings(points: list[_PointProjection], metrics: list[MetricCell]) -> PointEndings:
    losses = Counter(
        row.confirmed_loss for row in points if row.confirmed_loss is not None
    )
    estimates: dict[str, dict[Side, MetricEvidence]] = defaultdict(dict)
    for cell in metrics:
        if cell.metric_id != "point.terminal_cause_count" or cell.side is None:
            continue
        evidence = cell.evidence
        if evidence is None:
            raise ValueError("Missing practical evidence for the saved loss breakdown")
        cause = evidence.filters.get("terminal_cause")
        if not isinstance(cause, str) or cause not in TERMINAL_CAUSES_BY_SOURCE["manual_confirmed"]:
            raise ValueError("Unexpected saved loss cause")
        estimates[cause][cell.side] = evidence

    causes = []
    for cause in TERMINAL_CAUSES_BY_SOURCE["manual_confirmed"]:
        sides = estimates[cause]
        if sides.keys() != {"A", "B"}:
            raise ValueError(f"Missing saved loss counts for {cause}")
        a, b = sides["A"], sides["B"]
        if a.practical is None or b.practical is None:
            raise ValueError("Missing practical evidence for the saved loss breakdown")
        breakdown = None
        if a.estimated_input_breakdown is not None or b.estimated_input_breakdown is not None:
            if a.estimated_input_breakdown is None or b.estimated_input_breakdown is None:
                raise ValueError("Inconsistent estimation modes for the saved loss breakdown")
            breakdown = SideEstimatedInputBreakdown(A=a.estimated_input_breakdown, B=b.estimated_input_breakdown)
        causes.append(PointEnding(
            cause=cause,
            estimated_input_count=SideCounts(A=a.estimated_input_count, B=b.estimated_input_count),
            estimated_input_breakdown=breakdown,
            lost=LostCounts(
                A=a.practical.numerator if a.practical.value is not None else None,
                B=b.practical.numerator if b.practical.value is not None else None,
            ),
            confirmed_lost=LostCounts(
                A=losses[cause, "A"] if losses else None,
                B=losses[cause, "B"] if losses else None,
            ),
            practical=SidePracticalMetricEvidence(A=a.practical, B=b.practical),
        ))
    return PointEndings(causes=causes, excluded_points=len(points) - losses.total())


def _sequence_games(point: CanonicalPoint, when: str) -> CountPair | None:
    games = sequence_fact(point.sequence, f"games_{when}")
    if games is None:
        return None
    return count_from_dict({"games": games, "points": [0, 0]}).games


def _games(
    rows: list[_PointProjection], rules: ScoringRules | None
) -> tuple[list[Game], MatchResult]:
    groups: dict[CountPair, list[_PointProjection]] = defaultdict(list)
    for row in rows:
        if row.games_before is not None:
            groups[row.games_before].append(row)
    # Alternatives may place different observed points in the same game with
    # incompatible before-counts. Only publish a game when the counts agree.
    indexes = Counter(sum(before) for before in groups)
    games = []
    result = MatchResult(games=None, winner=None, status="unknown")
    for before, points in sorted(groups.items(), key=lambda item: sum(item[0])):
        if indexes[sum(before)] != 1:
            continue
        after = only_known(row.games_at_close for row in points)
        winner = _game_winner(before, after)
        server = only_known(
            row.point.server.side for row in points if row.point.server is not None
        )
        is_final = (
            rules is not None
            and game_rule(rules, ScoreCount(games=before)).kind == "final_game"
        )
        games.append(
            Game(
                index=sum(before),
                server=server,
                winner=winner,
                games_after=_counts(after) if after is not None else None,
                is_final_game=is_final,
            )
        )
        if (
            rules is not None
            and after is not None
            and match_over(rules, ScoreCount(games=after))
        ):
            if result.winner is not None:
                raise ValueError("Match has multiple resolved final scores")
            confirmed = any(
                row.games_at_close == after and row.score_confirmed for row in points
            )
            result = MatchResult(
                games=_counts(after),
                winner=winner,
                status="confirmed" if confirmed else "estimated",
            )
    return games, result


def _game_winner(before: CountPair, after: CountPair | None) -> Side | None:
    if after is None:
        return None
    change = (after[0] - before[0], after[1] - before[1])
    if change == (1, 0):
        return "A"
    if change == (0, 1):
        return "B"
    raise ValueError("A persisted game boundary must award one game to one side")
