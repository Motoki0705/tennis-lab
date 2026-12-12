"""Persist one pinned annotated match and its sequence projection atomically."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import Connection, Engine, insert, select, update

from src.tennis_scene.analytics.db.models import SCHEMA_VERSION, Base
from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.ingest.annotation import AnnotatedClip
from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.analytics.ingest.store import (
    _insert,
    annotation_clip_fields,
    annotation_clip_metadata,
    ensure_ingest_run,
    store_annotation_events,
)
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, MATCH_SEQUENCE_SOURCE
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.baseline import BASELINE_VERSION
from src.tennis_scene.analytics.point_outcome.sequence.match import MatchObservations
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    resolve_clip_timing,
)
from src.tennis_scene.analytics.point_outcome.sequence.opening import OpeningEnd
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    BOUNDED_RESULT_VERSION,
    ESTIMATOR,
    RESULT_VERSION,
    JointProjection,
    SequenceProjection,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    ONE_POINT_PER_CLIP_INFEASIBLE,
    sequence_rule_settings,
)
from src.tennis_scene.analytics.statistics_attribution import group_rows

_TABLES = Base.metadata.tables
_BASELINE_RESULT_VERSION = "match_sequence.v1"
Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class SequenceComparison:
    estimator: str
    observation_sha256: str
    player_evidence_sha256: str

    def __post_init__(self) -> None:
        if self.estimator not in (BASELINE_VERSION, ESTIMATOR):
            raise ValueError("Unknown annotated sequence comparison estimator")
        sha256_value(self.observation_sha256, "comparison observation")
        sha256_value(self.player_evidence_sha256, "comparison player evidence")


def point_columns(
    projection: Mapping[str, Any],
    *,
    source_event_frames: Mapping[str, int] | None = None,
) -> Row:
    facts = projection["facts"]
    start = facts["point_start"]["confirmed"]
    end = facts["point_end"]["confirmed"]
    if source_event_frames is not None:
        # S4 reads the original annotation timeline. The sequence facts retain
        # the estimated timing and common point rows link to release frames.
        anchor = projection["anchor_source_event_id"]
        terminal = facts["terminal_event_id"]["confirmed"]
        start = source_event_frames[anchor] if start is not None else None
        end = source_event_frames[terminal] if end is not None and terminal else None
    before = facts["score_before"]["confirmed"]
    after = facts["score_after"]["confirmed"]
    cause = facts["terminal_cause"]["confirmed"]
    return {
        "point_key": projection["projection_key"],
        "match_point_key": f"{projection['clip_id']}:{projection['projection_key']}",
        "start_frame": start,
        "end_frame": end,
        "score_status": "auto"
        if before is not None and after is not None
        else "unknown",
        "score_source": MATCH_SEQUENCE_SOURCE,
        "score_before_json": before,
        "score_after_json": after,
        "server_team": facts["server_team"]["confirmed"],
        "winner_team": facts["winner_team"]["confirmed"],
        "terminal_cause": cause or "unknown",
        "terminal_cause_source": MATCH_SEQUENCE_SOURCE
        if cause is not None
        else "unknown",
    }


def attempt_columns(attempt: Mapping[str, Any]) -> Row:
    facts = attempt["facts"]
    result = facts["result"]["confirmed"]
    return {
        "serve_number": facts["number"]["confirmed"],
        "replay_index": facts["replay_index"]["confirmed"],
        "result": result or "unknown",
        "fault_cause": facts["fault_cause"]["confirmed"] if result == "fault" else None,
        "source_kind": MATCH_SEQUENCE_SOURCE,
    }


def _bounce_positions(clip: AnnotatedClip, track: BallTrajectory) -> Row:
    """Pin release-frame observations for serves interrupted by excluded bounces."""
    return {
        event.source_event_id: {
            "frame": event.frame, "xyz_m": list(track.xyz(event.frame)),
            "source": track.source([event.frame]),
        }
        for event in clip.events
        if event.kind == "bounce" and event.adopted and event.in_point and track.valid[event.frame]
    }


def _backfill_bounces(
    connection: Connection, owner: int, match_id: int, positions: dict[str, Row],
) -> None:
    """Add estimate-only observations to the same verified release on re-ingest."""
    clips = _TABLES["clips"]
    query = select(clips.c.id, clips.c.clip_id, clips.c.metadata_json).where(
        clips.c.owner_team_id == owner, clips.c.match_context_id == match_id,
    ).with_for_update()
    for row_id, clip_id, metadata in connection.execute(query):
        samples = positions[clip_id]
        if "adopted_bounce_positions" in metadata:
            if metadata["adopted_bounce_positions"] != samples:
                raise ValueError("Adopted bounce positions differ from the pinned release")
            continue
        connection.execute(update(clips).where(clips.c.id == row_id).values(
            metadata_json={**metadata, "adopted_bounce_positions": samples},
        ))


def _store_clip(
    connection: Connection,
    owner: int,
    match_id: int,
    sequence_id: int,
    clip: AnnotatedClip,
    projections: list[Row],
    options: list[Row],
    transitions: list[Row],
    *,
    scene_schema: int,
    manifest: str,
    bounded: bool,
    bounce_positions: Row,
) -> None:
    common = {"owner_team_id": owner, "match_context_id": match_id}
    clip_id = _insert(
        connection,
        _TABLES["clips"],
        {
            **common,
            **annotation_clip_fields(clip, scene_schema),
            "metadata_json": {
                **annotation_clip_metadata(clip),
                "adopted_bounce_positions": bounce_positions,
                "input_mode": ANNOTATED_SEQUENCE,
            },
        },
    )
    scope = {**common, "clip_id": clip_id, "sequence_run_id": sequence_id}
    clip_scope = {"owner_team_id": owner, "clip_id": clip_id}
    point_scope = {**common, "clip_id": clip_id}
    source_frames = (
        {event.source_event_id: event.frame for event in clip.events} if bounded else None
    )
    points, members = {}, {}
    for row in projections:
        if not row["evidence"]["same_point"]:
            continue
        stored_point_id = _insert(
            connection, _TABLES["points"],
            {**point_scope, **point_columns(row, source_event_frames=source_frames)},
        )
        points[row["projection_key"]] = stored_point_id
        for key in row["evidence"]["member_source_event_ids"]:
            if key in members:
                raise ValueError(
                    f"{clip.clip_id}/{key}: contact has multiple sequence points"
                )
            members[key] = stored_point_id
    events = store_annotation_events(
        connection,
        owner,
        clip_id,
        clip,
        members.keys(),
        members,
        manifest_sha256=manifest,
        scene_schema_version=scene_schema,
    )
    serve_rows = []
    for row in projections:
        point_id = points.get(row["projection_key"])
        anchor = row["anchor_source_event_id"]
        _insert(
            connection,
            _TABLES["match_sequence_points"],
            {
                **scope,
                "point_id": point_id,
                "anchor_event_id": events[anchor] if anchor is not None else None,
                **{
                    key: value
                    for key, value in row.items()
                    if key not in ("clip_id", "anchor_source_event_id")
                },
            },
        )
        if point_id is None:
            continue
        facts = row["facts"]
        deciding = facts["deciding_contact_event_id"]["confirmed"]
        terminal = facts["terminal_event_id"]["confirmed"]
        point_table = _TABLES["points"]
        connection.execute(
            update(point_table)
            .where(point_table.c.id == point_id)
            .values(
                evidence_json={
                    "point_outcome_hold_reason": facts["terminal_cause"]["hold_reason"],
                    "deciding_contact_ball_event_id": events[deciding]
                    if deciding is not None
                    else None,
                    "terminal_ball_event_id": events[terminal]
                    if terminal is not None
                    else None,
                },
            )
        )
        bound = sorted(
            (
                (key, attempt)
                for key, attempt in row["attempts"].items()
                if attempt["same_point"] and members.get(key) == point_id
            ),
            key=lambda item: (item[1]["frame"], item[0]),
        )
        for index, (key, attempt) in enumerate(bound):
            serve_rows.append(
                {
                    **clip_scope,
                    "point_id": point_id,
                    "ball_event_id": events[key],
                    "attempt_index": index,
                    **attempt_columns(attempt),
                    "evidence_json": {
                        "source_event_id": key,
                        "evidence_ball_event_ids": [
                            events[item] for item in attempt["source_event_ids"]
                        ],
                        "sequence_hold_reasons": attempt["hold_reasons"],
                    },
                }
            )
    if serve_rows:
        connection.execute(insert(_TABLES["serve_attempts"]), serve_rows)
    option_ids = {}
    if options:
        table = _TABLES["match_sequence_options"]
        option_ids = dict(
            connection.execute(
                insert(table).returning(table.c.option_index, table.c.id),
                [{**row, **scope} for row in options],
            )
            .tuples()
            .all()
        )
    if transitions:
        connection.execute(
            insert(_TABLES["match_sequence_transitions"]),
            [
                {
                    **{
                        key: value
                        for key, value in row.items()
                        if key != "option_index"
                    },
                    **scope,
                    "option_id": option_ids[row["option_index"]],
                }
                for row in transitions
            ],
        )


def _stored_projection(connection: Connection, run: Mapping[str, Any]) -> str:
    clips, events, options, points, transitions = (
        _TABLES[name]
        for name in (
            "clips",
            "ball_events",
            "match_sequence_options",
            "match_sequence_points",
            "match_sequence_transitions",
        )
    )
    groups = {}
    fields = {
        points: ("projection_key", "anchor_frame", "facts", "attempts", "evidence"),
        options: ("option_index", "start_frame", "stop_frame", "status", "evidence"),
        transitions: (
            "start_layer",
            "stop_layer",
            "before_state",
            "after_state",
            "before",
            "after",
            "facts",
            "evidence",
        ),
    }
    for table, columns in fields.items():
        query = select(clips.c.clip_id, *(table.c[name] for name in columns)).join(
            clips,
            clips.c.id == table.c.clip_id,
        )
        if table is points:
            query = query.add_columns(
                events.c.source_event_id.label("anchor_source_event_id")
            ).outerjoin(
                events,
                events.c.id == table.c.anchor_event_id,
            )
        if table is transitions:
            query = query.add_columns(options.c.option_index).join(
                options, options.c.id == table.c.option_id
            )
        groups[table.name.removeprefix("match_sequence_")] = [
            dict(row)
            for row in connection.execute(
                query.where(table.c.sequence_run_id == run["id"]).order_by(table.c.id),
            ).mappings()
        ]
    digest: str = digest_json(
        {
            **groups,
            "rejected_groups": run["rejected_groups"],
            "layer_count": run["layer_count"],
        }
    )
    return digest


def persist_annotated_sequence(
    engine: Engine,
    owner_team_id: int,
    observed: MatchObservations,
    result: SequenceProjection,
    *,
    identity_condition: str,
    source_head: str,
    comparison: SequenceComparison | None = None,
    opening: OpeningEnd | None = None,
) -> Row:
    release = observed.release
    setup = observed.match.setup
    settings = {
        "events": observed.match.condition,
        "boundaries": observed.match.boundaries,
        "opening": "unknown",
        "initial": [asdict(item) for item in setup.initial],
        "identity": identity_condition,
        "discipline": setup.discipline,
        "rules": {
            "type": setup.rules.sport,
            "version": setup.rules.profile.version,
            "match_games": 2 * setup.rules.games_to_win - 1,
        },
        "player_weight": 0.5,
        "repair_weight": 2.0,
    }
    estimator = ESTIMATOR if comparison is None else comparison.estimator
    bounded = False
    held = False
    if isinstance(result, JointProjection):
        settings["terminal_mode"] = result.terminal_mode
        bounded = result.sequence_rules == "bounded_single_point"
        if bounded:
            settings["sequence_rules"] = result.sequence_rules
            settings["sequence_rule_settings"] = sequence_rule_settings(result.sequence_rules)
            if opening is not None:
                settings["opening"] = "first_server_a"
                settings["opening_evidence"] = asdict(opening)
        if result.hold_reason is not None:
            if not bounded or result.hold_reason != ONE_POINT_PER_CLIP_INFEASIBLE:
                raise ValueError("Unexpected whole-match sequence hold")
            held = True
    result_version = (
        _BASELINE_RESULT_VERSION
        if estimator == BASELINE_VERSION
        else BOUNDED_RESULT_VERSION
        if bounded
        else RESULT_VERSION
    )
    views = {clip.clip_id: clip for clip in observed.match.clips}
    bounce_positions = {
        clip.clip_id: _bounce_positions(clip, views[clip.clip_id].track) for clip in release.clips
    }
    pins = {
        **observed.pins,
        "inactive_ball_intervals_sha256": digest_json({
            clip.clip_id: clip.provenance["inactive_ball_intervals"] for clip in release.clips
        }),
        "c16": (
            observed.pins["c16"]
            if comparison is None
            else comparison.player_evidence_sha256
        ),
    }
    if comparison is not None:
        pins["comparison_observation_sha256"] = comparison.observation_sha256
        settings["comparison_estimator"] = estimator
        if estimator == BASELINE_VERSION:
            del settings["player_weight"], settings["repair_weight"]
            settings["score_prefix_observations"] = "service"
    # JSONB decodes arrays as lists, including the immutable score vectors.
    from json import dumps, loads

    settings = loads(dumps(settings))
    input_sha = digest_json(
        {"version": result_version, "settings": settings, "pins": pins}
    )
    projection = asdict(result)
    # The inference choices identify the input, and the digest covers the stored rows.
    if isinstance(result, JointProjection):
        del projection["terminal_mode"], projection["sequence_rules"], projection["hold_reason"]
    result_sha = digest_json(projection)
    summary = {
        "input_mode": ANNOTATED_SEQUENCE,
        "event_source": "annotation",
        "oracle_clip_boundaries": False,
        "identity_condition": identity_condition,
        "identity_links_sha256": pins["player_identity_links_sha256"],
        "result_version": result_version,
        "input_sha256": input_sha,
    }
    if comparison is not None:
        summary["comparison_estimator"] = estimator
    if isinstance(result, JointProjection):
        summary["terminal_mode"] = result.terminal_mode
        if bounded:
            summary["sequence_rules"] = result.sequence_rules
        if held:
            summary["hold_reason"] = result.hold_reason
    identity = {
        "owner_team_id": owner_team_id,
        "dataset_id": release.dataset_id,
        "video_id": release.video_id,
        "match_manifest_sha256": release.manifest_sha256,
        "projects_json_sha256": None,
        "manual_supplement_sha256": None,
        "derived_inputs_sha256": input_sha,
        "schema_version": SCHEMA_VERSION,
        "definition_version": result_version,
    }
    matches, runs = _TABLES["match_contexts"], _TABLES["match_sequence_runs"]
    points = group_rows(result.points, "clip_id")
    options = group_rows(result.options, "clip_id")
    transitions = group_rows(result.transitions, "clip_id")
    clips = {clip.clip_id: clip for clip in release.clips}
    if set(clips) != points.keys():
        raise ValueError("Annotated sequence output must cover every pinned clip")
    if held:
        if options or transitions or any(
            row["evidence"]["same_point"]
            or row["evidence"]["hold_reason"] != ONE_POINT_PER_CLIP_INFEASIBLE
            for row in result.points
        ):
            raise ValueError("A held match cannot have supported points or transitions")
    elif (
        set(clips) != options.keys()
        or not transitions.keys() <= clips.keys()
        or (estimator == ESTIMATOR and set(clips) != transitions.keys())
    ):
        raise ValueError("Annotated sequence output must cover every pinned clip")
    for clip_id, clip_options in options.items():
        contacts = {
            event.source_event_id: event.frame
            for event in clips[clip_id].events
            if event.adopted
        }
        timed_clip = resolve_clip_timing(views[clip_id]) if bounded else None
        for row in clip_options:
            if timed_clip is None:
                expected = {
                    key for key, frame in contacts.items()
                    if row["start_frame"] <= frame < row["stop_frame"]
                }
            else:
                window = row["evidence"].get("observation_window")
                if (
                    not isinstance(window, list)
                    or len(window) != 2
                    or any(type(frame) is not int for frame in window)
                    or not 0 <= window[0] < window[1] <= len(timed_clip.track.valid)
                ):
                    raise ValueError(
                        f"{clip_id}: option {row['option_index']} needs a valid observation window"
                    )
                expected = {
                    event.source_event_id
                    for event in timed_clip.events_in_window(*window)
                }
            sources = row["evidence"].get("source_event_ids")
            if (
                not isinstance(sources, list)
                or not all(isinstance(key, str) for key in sources)
                or len(sources) != len(expected)
                or set(sources) != expected
                or not expected <= contacts.keys()
            ):
                raise ValueError(
                    f"{clip_id}: option {row['option_index']} source_event_ids "
                    "must match the adopted contacts in the observation window"
                )
    with engine.begin() as connection:
        ingest_id, created = ensure_ingest_run(connection, identity, summary)
        if created:
            match_id = _insert(
                connection,
                matches,
                {
                    "owner_team_id": owner_team_id,
                    "ingest_run_id": ingest_id,
                    "dataset_id": release.dataset_id,
                    "video_id": release.video_id,
                    "match_key": release.video_id,
                    "sport_type": setup.rules.sport,
                    "rules_json": settings["rules"],
                    "time_conversion_json": {
                        "convention": "local_time = global_time + offset_sec"
                    },
                },
            )
            sequence_id = _insert(
                connection,
                runs,
                {
                    "owner_team_id": owner_team_id,
                    "match_context_id": match_id,
                    "result_version": result_version,
                    "estimator": estimator,
                    "rule_version": setup.rules.profile.version,
                    "source_head": source_head,
                    "input_sha256": input_sha,
                    "result_sha256": result_sha,
                    "settings": settings,
                    "input_pins": pins,
                    "rejected_groups": result.rejected_groups,
                    "layer_count": result.layer_count,
                },
            )
            for clip_id in points:
                _store_clip(
                    connection,
                    owner_team_id,
                    match_id,
                    sequence_id,
                    clips[clip_id],
                    points[clip_id],
                    options.get(clip_id, []),
                    transitions.get(clip_id, []),
                    scene_schema=release.scene_schema_version,
                    manifest=release.manifest_sha256,
                    bounded=bounded,
                    bounce_positions=bounce_positions[clip_id],
                )
        else:
            stored = (
                connection.execute(
                    select(runs)
                    .join(matches, matches.c.id == runs.c.match_context_id)
                    .where(
                        matches.c.ingest_run_id == ingest_id,
                        runs.c.owner_team_id == owner_team_id,
                    ),
                )
                .mappings()
                .one()
            )
            match_id, sequence_id = stored["match_context_id"], stored["id"]
            if (
                stored["input_sha256"] != input_sha
                or stored["result_version"] != result_version
                or stored["estimator"] != estimator
                or stored["settings"] != settings
                or stored["input_pins"] != pins
                or stored["result_sha256"] != result_sha
                or _stored_projection(connection, stored) != result_sha
            ):
                raise ValueError(
                    "Stored annotated sequence differs from the fixed projection"
                )
            _backfill_bounces(connection, owner_team_id, match_id, bounce_positions)
    return {
        "ingest_run_id": ingest_id,
        "match_context_id": match_id,
        "sequence_run_id": sequence_id,
        "result_sha256": result_sha,
    }
