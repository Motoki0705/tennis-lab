"""Build every dictionary metric from canonical points and physical contacts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any, Literal

from src.tennis_scene.analytics.facts.contracts import Decision, FactKind, FactLedger
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.geometry import geometry_bin_version
from src.tennis_scene.analytics.input_policy import InputPolicy, match_scoring_rules
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    METRIC_DEFINITIONS,
    REVIEWED_SEQUENCE,
    SCORE_METRICS,
    MetricDefinition,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    AUTO_SCORE_VERSION,
    SCORE_EVIDENCE,
)
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    POSITION_TABLE,
)
from src.tennis_scene.analytics.serve_analysis import observe_serves
from src.tennis_scene.analytics.serve_conditions import SERVE_METRIC_AXES
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_scene.analytics.statistics_cells import (
    REVIEWED_WINNER_METRICS,
    Cell,
    evaluate_cell,
)
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_CONFIRMATION,
    PREDICTED_CONTACT_POLICIES,
    SEQUENCE_SERVICE_RATE_ROUTES,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_inputs import (
    CanonicalPoint,
    StatisticsInput,
    practical_input,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_point_samples import (
    PLAYER_LOSS_METRICS,
    game_sample,
    point_identity,
    point_role,
    point_sample,
    rally_sample,
    return_sample,
    serve_analysis_sample,
)
from src.tennis_scene.analytics.statistics_position_samples import position_cells
from src.tennis_scene.analytics.statistics_samples import (
    Sample,
    Subject,
    excluded_unit,
    unknown_unit,
)
from src.tennis_scene.analytics.statistics_score_candidates import (
    RateUnit,
    score_candidate_population,
)
from src.tennis_scene.analytics.statistics_scoring import score_populations
from src.tennis_scene.analytics.statistics_sequence import (
    SequenceRatePopulation,
    pair_point,
)
from src.tennis_scene.analytics.statistics_shot_samples import (
    SHOT_POINT_METRICS,
    metric_filters,
    shot_point_sample,
    shot_sample,
)

_PRACTICAL_WINNER_METRICS = REVIEWED_WINNER_METRICS - {POSITION_METRIC}
_SCORE_SUPPORT_KINDS = frozenset((
    FactKind.SCORE_BEFORE, FactKind.SCORE_AFTER, FactKind.POINT_WINNER,
    FactKind.POINT_SERVER_TEAM, FactKind.POINT_SERVER_PAIR, FactKind.POINT_SERVER_PLAYER,
))


def _candidate_sample(
    unit: RateUnit, *, game: bool, route: ConfirmationRoute | None = None,
) -> Sample:
    if unit.hold_reason is not None:
        return unknown_unit(unit.point_id, unit.hold_reason).with_estimates(*unit.estimates)
    assert unit.point_id is not None
    if unit.outcomes == {"outside"}:
        return excluded_unit(
            unit.point_id,
            "outside_service_population" if route is not None
            else "outside_played_games" if game else "not_a_played_opportunity",
        ).with_estimates(*unit.estimates)
    route = route or (
        ConfirmationRoute.AUTO_GAME_LEDGER if game else ConfirmationRoute.AUTO_SCORE_OPPORTUNITY
    )
    return Sample(
        unit.point_id, route=route, points=unit.point_ids,
        estimates=unit.estimates,
        candidate_outcomes=tuple(sorted(unit.outcomes)),
    )


def aggregate_statistics(
    tables: Tables, *, generation: str, input_policy: InputPolicy | None = None,
    ledger: FactLedger | None = None,
    fact_policy: FactPolicy | None = None,
    practical: StatisticsInput | None = None,
) -> tuple[StatisticsInput, list[Cell]]:
    if fact_policy is not None and ledger is None:
        raise ValueError("A fact policy requires the scope's fact ledger")
    if practical is not None and fact_policy is not None:
        raise ValueError("Use the fact policy or the bound practical input")
    data = statistics_input(tables, input_policy=input_policy, ledger=ledger)
    if practical is not None and practical.best_estimate != data.best_estimate:
        raise ValueError("Statistics readings disagree on estimation mode")
    if (
        data.best_estimate and practical is not None
        and practical.reading is not None and practical.reading.policy is not None
    ):
        raise ValueError("Choose best estimates or a fact policy")
    if practical is None and ledger is not None:
        practical = practical_input(tables, ledger, input_policy, fact_policy)
    mode = input_policy.mode if input_policy is not None else "gt"
    scope: dict[str, Any] = {"generation": generation}
    outcome_gt = input_policy.outcome_gt if input_policy is not None else None
    if input_policy is not None:
        scope.update(mode=mode, input_policy=input_policy.to_record())
    if mode == ANNOTATED_SEQUENCE:
        runs = tables.get("ingest_runs", ())
        comparison = runs[0]["summary_json"].get("comparison_estimator") if runs else None
        if comparison is not None:
            scope["comparison_estimator"] = comparison
    return data, aggregate_cells(
        tables, data, scope=scope, reference=mode in ("auto", ANNOTATED_SEQUENCE),
        reference_below_high=outcome_gt is not None and outcome_gt.reference_below_high,
        practical=practical,
    )


@dataclass(frozen=True)
class FirstServe:
    """A first serve in the practical ``serve.first_in_rate`` of a player."""

    player: str
    result: Literal["in", "fault"]


class PracticalPopulation:
    """Metric populations evaluated from the scope's single practical reading."""

    def __init__(
        self, tables: Tables, data: StatisticsInput, *, sequence: bool,
        clip_subset: frozenset[int] | None, reference_below_high: bool,
    ) -> None:
        reading = data.reading
        if reading is None or not reading.practical:
            raise ValueError("Practical statistics require admitted ledger facts")
        self.reading = reading
        self.reference_below_high = reference_below_high
        match = tables["match_contexts"][0]
        self.games, self.opportunities = score_populations(data.points, match)
        self.score_points = {point.id: point for point in data.points if point.id is not None}
        if clip_subset is not None:
            data = _statistics_subset(tables, data, clip_subset)
        self.data = data
        self.points = {point.id: point for point in data.points if point.id is not None}
        if clip_subset is not None:
            self.games = [game for game in self.games if game.point_ids and all(key in self.points for key in game.point_ids)]
        self.pair_points = tuple(pair_point(point, reading) for point in data.points) if sequence else data.points
        self.serves = tuple(observe_serves(tables, data))
        held_clips = {point.clip_id for point in data.points if point.sequence_point_ids and point.id is None}
        self.orphans = tuple(point for point in data.orphan_shot_groups if point.clip_id not in held_clips)

    @classmethod
    def of_match(cls, tables: Tables, data: StatisticsInput, policy: InputPolicy) -> PracticalPopulation:
        """The population behind the practical values that this policy saves for the whole match."""
        outcome_gt = policy.outcome_gt
        return cls(
            tables, data, sequence=policy.mode == ANNOTATED_SEQUENCE, clip_subset=None,
            reference_below_high=outcome_gt is not None and outcome_gt.reference_below_high,
        )

    def first_serves(self) -> dict[int, FirstServe]:
        """Find the serve attempts that ``serve.first_in_rate`` counts for its players.

        The number of an attempt is not enough to tell them: the rate also needs a
        usable basis for it, a known result and agreement within the point. Of
        several agreeing attempts, the earliest stands for the point.
        """
        definition = METRIC_DEFINITIONS["serve.first_in_rate"]
        return {
            min(sample.attempts): FirstServe(player, "in" if sample.numerator_ids else "fault")
            for player in self.data.players
            for sample in self.samples(definition, Subject("player", player), {})
            if sample.numerator_ids is not None
        }

    def samples(self, definition: MetricDefinition, subject: Subject, filters: Row) -> Iterable[Sample]:
        metric = definition.metric_id
        if definition.unit == "shot_attempt":
            yield from (shot_sample(metric, subject, shot, filters, reading=self.reading) for shot in self.data.contacts)
            return
        if metric in SERVE_METRIC_AXES:
            for serve in self.serves:
                yield serve_analysis_sample(metric, subject, serve, filters["bins"], practical=True)
            return
        if definition.unit == "game":
            for game in self.games:
                yield self._score_sources(game_sample(
                    metric, subject, game, self.points, best_estimate=self.data.best_estimate,
                ))
            return
        points = (
            self.data.points if subject.kind == "team" or (
                subject.kind == "player" and metric in PLAYER_LOSS_METRICS
            ) else self.pair_points
        )
        if metric in SHOT_POINT_METRICS:
            points = (*points, *self.orphans)
        for point in points:
            if metric in SHOT_POINT_METRICS:
                sample = shot_point_sample(metric, subject, point, filters, reading=self.reading)
            elif definition.unit == "serve_attempt":
                sample = return_sample(subject, point)
            else:
                sample = point_sample(
                    metric, subject, point, filters, self.opportunities,
                    reference_below_high=self.reference_below_high, practical=True,
                    best_estimate=self.data.best_estimate,
                )
            if sample is not None:
                sample = self._point_sources(sample, point, metric)
                yield self._score_sources(sample) if metric.startswith("score.") else sample

    def _score_sources(self, sample: Sample) -> Sample:
        """Include predictions that establish the complete game supporting a sample."""
        if sample.numerator_ids is None:
            return sample
        facts = (
            self.reading.by_id[fact_id]
            for point_id in sample.points
            for view in self.score_points[point_id].local
            for fact_id in view.row.get("ledger_fact_ids", ())
        )
        sources = self.reading.sources(
            fact for fact in facts
            if fact.decision == Decision.HELD and fact.kind in _SCORE_SUPPORT_KINDS
        )
        return replace(sample, practical_sources=(*sample.practical_sources, *sources))

    def _point_sources(self, sample: Sample, point: CanonicalPoint, metric: str) -> Sample:
        if sample.numerator_ids is None:
            return sample
        kinds: set[FactKind] = set()
        if point_role(metric) is not None or metric in SERVE_METRIC_AXES or metric.startswith("score."):
            kinds.update((FactKind.POINT_SERVER_TEAM, FactKind.POINT_SERVER_PAIR))
        if metric in _PRACTICAL_WINNER_METRICS:
            kinds.update((FactKind.POINT_WINNER, FactKind.POINT_WINNER_PAIR))
        if metric in PLAYER_LOSS_METRICS or metric == "point.terminal_cause_count":
            kinds.add(FactKind.TERMINAL_CAUSE)
        sources = self.reading.sources(
            self.reading.by_id[fact_id] for view in point.local for fact_id in view.row.get("ledger_fact_ids", ())
            if self.reading.by_id[fact_id].kind in kinds
        )
        attempt_sources = {
            source for attempt in point.attempts if attempt["id"] in sample.attempts
            for source in attempt.get("practical_sources", ())
        }
        return replace(sample, practical_sources=(*sample.practical_sources, *sources, *sorted(attempt_sources)))


def _statistics_subset(tables: Tables, data: StatisticsInput, clip_subset: frozenset[int]) -> StatisticsInput:
    all_clips = {clip["id"] for clip in tables["clips"]}
    if not clip_subset or not clip_subset <= all_clips:
        raise ValueError("Statistics require a non-empty subset of ingest clips")
    for point in data.points:
        origins = {view.row["clip_id"] for view in point.local}
        if origins & clip_subset and origins - clip_subset:
            raise ValueError("A canonical point spans the statistics subset boundary")
    return replace(
        data,
        points=tuple(point for point in data.points if point.clip_id in clip_subset),
        contacts=tuple(shot for shot in data.contacts if shot.views[0].event["clip_id"] in clip_subset),
        orphan_shot_groups=tuple(point for point in data.orphan_shot_groups if point.clip_id in clip_subset),
    )


def aggregate_cells(
    tables: Tables, data: StatisticsInput, *, scope: Row, reference: bool,
    inferred_point_reference: bool = False,
    reference_below_high: bool = False,
    clip_subset: frozenset[int] | None = None,
    practical: StatisticsInput | None = None,
) -> list[Cell]:
    """Evaluate cells, computing score context before any clip selection."""
    spatial_bin_version = geometry_bin_version(tables.get("shot_geometry_features", ()))
    sequence = scope.get("mode") == ANNOTATED_SEQUENCE
    if sequence and clip_subset is not None:
        comparison = scope.get("comparison_estimator")
        if comparison is None or comparison != tables["ingest_runs"][0]["summary_json"].get(
            "comparison_estimator"
        ):
            raise ValueError("Annotated sequence statistics require the whole match")
    auto_identity = any(
        row.get("evidence_json", {}).get("source") == "auto_link" for row in tables["player_identity_maps"]
    )
    predicted_events = any(row.get("event_source", "annotation") != "annotation" for row in tables["ball_events"])
    match = tables["match_contexts"][0]
    runs = tables.get("ingest_runs", ())
    config = runs[0]["summary_json"].get(SCORE_EVIDENCE, {}) if runs else {}
    sequence_population = None
    if sequence or scope.get("mode") == REVIEWED_SEQUENCE:
        rules = match_scoring_rules(match)
        if rules is None:
            raise ValueError("Annotated sequence statistics require valid scoring rules")
        if sequence:
            sequence_population = SequenceRatePopulation(
                tables, data.points, rules, clip_subset=clip_subset,
                inactive_contacts=data.inactive_contacts, path=data.sequence_path,
                best_estimate=data.best_estimate,
            )
    candidate_population = None
    if config.get("estimator_version") == AUTO_SCORE_VERSION:
        rules = match_scoring_rules(match)
        if rules is None:
            raise ValueError("Candidate score statistics require valid scoring rules")
        candidate_population = score_candidate_population(data.points, rules, best_estimate=data.best_estimate)
    games, opportunities = (
        score_populations(data.points, match)
        if candidate_population is None and sequence_population is None else ([], {})
    )
    if clip_subset is not None:
        data = _statistics_subset(tables, data, clip_subset)
    points = {point.id: point for point in data.points if point.id is not None}
    pair_points = tuple(pair_point(point, data.reading) for point in data.points) if sequence else data.points
    held_clips = {point.clip_id for point in data.points if point.sequence_point_ids and point.id is None}
    orphan_groups = tuple(point for point in data.orphan_shot_groups if point.clip_id not in held_clips)
    if clip_subset is not None:
        games = [
            game for game in games
            if game.point_ids and all(key in points for key in game.point_ids)
        ]
    subjects = (
        Subject("team", "A"),
        Subject("team", "B"),
        *(Subject("pair", pair) for pair in data.pairs),
        *(Subject("player", player) for player in data.players),
    )
    predicted_coverage = _predicted_coverage(tables, clip_subset)
    reading = data.reading
    serves = tuple(observe_serves(tables, data))
    practical_population = (
        PracticalPopulation(tables, practical, sequence=sequence, clip_subset=clip_subset,
                            reference_below_high=reference_below_high)
        if practical is not None else None
    )
    cells: list[Cell] = []
    for definition in METRIC_DEFINITIONS.values():
        metric_id = definition.metric_id
        if metric_id == POSITION_METRIC:
            rows = [
                row for row in tables.get(POSITION_TABLE, ())
                if clip_subset is None or row["clip_id"] in clip_subset
            ]
            if rows and scope.get("mode") == REVIEWED_SEQUENCE:
                cells.extend(position_cells(rows, scope, data.players, inactive_contacts=data.inactive_contacts))
            continue
        if metric_id.startswith("rally."):
            for point_id, point in points.items():
                cells.append(
                    evaluate_cell(
                        definition,
                        Subject("point", str(point_id)),
                        [_trace_sequence(rally_sample(metric_id, point), point, metric_id)],
                        scope,
                        reference=reference or (inferred_point_reference and point.inferred),
                        reference_below_high=reference_below_high,
                    )
                )
            continue
        uses_attribution = (
            definition.unit in ("shot_attempt", "serve_attempt")
            or metric_id.startswith("conditional.")
            or metric_id == "shot.unreturned_point_count"
        )
        reference_inputs = (
            reference or metric_id in SERVE_METRIC_AXES or metric_id == "conditional.landing_geometry_out_rate"
            or ((auto_identity or predicted_events) and uses_attribution)
            or (inferred_point_reference and definition.unit in ("point", "serve_attempt", "game"))
        )
        for filters in metric_filters(definition, data.contacts):
            for subject in subjects:
                if subject.kind not in definition.subject_types:
                    continue
                samples: Iterable[Sample]
                subject_points = (
                    data.points
                    if subject.kind == "team" or (
                        subject.kind == "player" and metric_id in PLAYER_LOSS_METRICS
                    )
                    else pair_points
                )
                if sequence_population is not None and metric_id in SCORE_METRICS:
                    sequence_units: Iterable[tuple[CanonicalPoint, RateUnit]] = sequence_population.units(
                        metric_id, subject.kind, subject.id,
                    )
                    samples = (
                        _trace_sequence(_candidate_sample(unit, game=definition.unit == "game"), point, metric_id)
                        for point, unit in sequence_units
                    )
                elif sequence_population is not None and (route := SEQUENCE_SERVICE_RATE_ROUTES.get(metric_id)) is not None:
                    samples = (
                        _trace_sequence(_candidate_sample(unit, game=False, route=route), point, metric_id)
                        for point, unit in sequence_population.service_units(metric_id, subject.kind, subject.id)
                    )
                elif candidate_population is not None and metric_id in SCORE_METRICS:
                    is_game = definition.unit == "game"
                    units: Iterable[RateUnit] = candidate_population.units(metric_id, subject.kind, subject.id)
                    if clip_subset is not None:
                        if is_game:
                            units = (
                                unit for unit in units
                                if unit.point_ids and all(key in points for key in unit.point_ids)
                            )
                        else:
                            units = (unit for unit in units if unit.point_id in points)
                    samples = (_candidate_sample(unit, game=is_game) for unit in units)
                elif definition.unit == "shot_attempt":
                    samples = (
                        shot_sample(metric_id, subject, shot, filters, reading=reading)
                        for shot in data.contacts
                    )
                elif definition.unit == "game":
                    samples = (
                        game_sample(metric_id, subject, game, points, best_estimate=data.best_estimate)
                        for game in games
                    )
                elif metric_id in SERVE_METRIC_AXES:
                    samples = (
                        serve_analysis_sample(metric_id, subject, serve, filters["bins"])
                        for serve in serves
                    )
                elif definition.unit == "serve_attempt":
                    samples = (
                        _trace_sequence(
                            point_identity(return_sample(subject, point), subject, point, metric_id), point, metric_id,
                        )
                        for point in subject_points
                    )
                elif metric_id in SHOT_POINT_METRICS:
                    samples = (
                        _trace_sequence(sample, point, metric_id)
                        for point in (*subject_points, *orphan_groups)
                        if (
                            sample := shot_point_sample(
                                metric_id, subject, point, filters
                            )
                        )
                        is not None
                    )
                else:
                    samples = (
                        _trace_sequence(point_identity(point_sample(
                            metric_id, subject, point, filters, opportunities,
                            reference_below_high=reference_below_high,
                            best_estimate=data.best_estimate,
                        ), subject, point, metric_id), point, metric_id)
                        for point in subject_points
                    )
                cells.append(
                    evaluate_cell(
                        definition,
                        subject,
                        samples,
                        {**filters, **scope},
                        reference=reference_inputs or (auto_identity and subject.kind in ("pair", "player")),
                        reference_below_high=reference_below_high,
                        predicted_contact_coverage=(
                            predicted_coverage if metric_id in PREDICTED_CONTACT_POLICIES else None
                        ),
                        practical_samples=(practical_population.samples(definition, subject, filters)
                                           if practical_population is not None else None),
                        spatial_bin_version=spatial_bin_version,
                    )
                )
    return cells


def _trace_sequence(sample: Sample, point: CanonicalPoint, metric: str) -> Sample:
    evidence = point.sequence_point_ids
    reviewed = any(view.reviewed_play is not None for view in point.local)
    if point.selected is not None or reviewed:
        play = [metric]
        if metric == "point.terminal_cause_count" and sample.reason != "point_won":
            play.append("terminal_cause")
        elif metric.startswith("serve.ace"):
            play.extend(("double_fault", "ace"))
        elif metric.startswith("serve.double_fault"):
            play.append("double_fault")
        elif metric == "return.in_play_rate":
            play.extend(("double_fault", "legal", "return"))
        elif metric == "shot.unreturned_point_count":
            play.extend(("double_fault", "unreturned"))
        elif metric.startswith("rally."):
            play.append("double_fault")
        if reviewed and "double_fault" in play:
            play.append("terminal_cause")
        if sample.reason not in ("other_point_role", "other_player"):
            sample = sample.with_estimates(*(
                item for view in point.local for name in play for item in view.play_inputs.get(name, ())
            ))
    if point.path_inputs:
        fields: list[str] = []
        if metric in ("conditional.point_win_rate", "conditional.landing_point_win_rate"):
            fields.append("outside_shots")
        if metric.startswith(("game.", "score.")):
            fields.extend(("server_team", "score_before"))
        if metric.startswith(("serve.", "return.")):
            fields.append("server_team")
        if metric in REVIEWED_WINNER_METRICS and (
            not sample.excluded or sample.reason in ("point_won", "other_player", OUTCOME_DEPENDENT_CONFIRMATION)
        ):
            fields.append("winner_team")
            if point.selected is not None and point.path_inputs.get("winner_team") is not None:
                fields.append("server_team")
        if metric == "point.terminal_cause_count" and not sample.excluded:
            fields.append("terminal_cause")
        if metric.startswith("rally."):
            fields.extend(("bounds", "terminal_cause"))
        if (metric.startswith(("serve.ace", "serve.double_fault")) or metric in (
            "return.in_play_rate", "shot.unreturned_point_count",
        )) and sample.reason not in ("other_point_role", "other_player"):
            fields.append("terminal_cause")
        sample = sample.with_estimates(*point.path_estimates(*fields))
        server = point.path_inputs.get("server_team")
        if "server_team" in fields and server is not None and server.table == "ball_events":
            kind = "pair" if server.field == "server_pair" else "team"
            for shot in point.shots:
                if any(view.id == server.row_id for view in shot.views):
                    sample = sample.with_estimates(*shot.estimates, *shot.attribution_inputs(kind))
    if sample.shots:
        sample = sample.with_estimates(*(
            item for shot in point.shots if shot.id in sample.shots for item in shot.estimates
        ))
    return replace(sample, sequence_points=evidence) if evidence else sample


def _predicted_coverage(
    tables: Tables,
    clip_subset: frozenset[int] | None = None,
) -> dict[str, Any] | None:
    streams = [
        row for row in tables.get("event_streams", ())
        if row["source_kind"] in ("rule", "model")
        and (clip_subset is None or row["clip_id"] in clip_subset)
    ]
    if not streams:
        return None
    return {
        "source": streams[0]["source_kind"],
        "event_stream_ids": sorted(row["id"] for row in streams),
        "clips_by_status": dict(sorted(Counter(row["status"] for row in streams).items())),
        "covered_frames": sum(
            end - start for row in streams for start, end in row["coverage"]
        ),
        "total_frames": sum(
            clip["num_frames"] for clip in tables["clips"]
            if clip_subset is None or clip["id"] in clip_subset
        ),
    }
