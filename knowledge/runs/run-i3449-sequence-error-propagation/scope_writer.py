"""Use C21's S2, S3 and S4 writers on each annotated sequence comparison scope."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from degraded import observation_fingerprint
from player_inputs import PlayerWindows
from sqlalchemy import Connection, Engine, RowMapping, select

from src.tennis_scene.analytics.comparison.stream_evidence import (
    read_stream_fingerprints,
)
from src.tennis_scene.analytics.db.geometry import _persist_run, _run_scope
from src.tennis_scene.analytics.db.hitters import _rows_from_scene, _upsert
from src.tennis_scene.analytics.db.identity import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
    _Clip,
    _group_rows,
    _native_identity_source,
    _owned_rows,
    _write_clip,
)
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.events import coverage_intervals
from src.tennis_scene.analytics.geometry_v4 import GeometryClip
from src.tennis_scene.analytics.hitter_v4 import V4Shot
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.identity.pairs import (
    CourtSpan,
    IdentitySpan,
    auto_link_spans,
    resolve_teams,
    stable_court_spans,
)
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.point_outcome.inputs import digest_json, oracle_events
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    MeijiObservations,
)
from src.tennis_scene.schema import SceneResult

Row = dict[str, Any]
_TABLES = Base.metadata.tables
_CONTACT_FIELDS = (
    "source_event_id",
    "frame",
    "kind",
    "subtype",
    "status",
    "frame_uncertainty",
    "court_side",
    "adopted_in_v4",
    "excluded_reason",
)


@dataclass(frozen=True, slots=True)
class IdentityObservation:
    scene: SceneResult
    identities: list[IdentitySpan]
    spans: list[CourtSpan]


@dataclass(frozen=True, slots=True)
class IdentityInputs:
    benchmark: IdentityBenchmark
    observations: dict[str, IdentityObservation]


def read_identity_inputs(meiji: Path, players: PlayerWindows) -> IdentityInputs:
    root = meiji / "benchmarks/multiview-v6"
    sidecars = players.identity.sidecars
    benchmark = IdentityBenchmark.load(root, V6_MANIFEST, sidecars=sidecars)
    inventories = {window.timeline.clip_id for window in players.windows}
    if benchmark.clips.keys() != inventories:
        raise ValueError("C21 identity and C16 windows cover different clips")
    observations = {}
    for key, source in benchmark.clips.items():
        scene, _ = source.read_scene(sidecars, external_auto_link=True)
        spans = auto_link_spans(key, scene, sidecars)
        observations[key] = IdentityObservation(
            scene, spans, stable_court_spans(scene, spans)
        )
    return IdentityInputs(benchmark, observations)


def _db_contacts(
    connection: Connection,
    owner: int,
    stored_clips: list[RowMapping],
    labels: dict[str, V4Clip],
) -> dict[int, list[RowMapping]]:
    events = _TABLES["ball_events"]
    streams = _TABLES["event_streams"]
    ids = [row["id"] for row in stored_clips]
    by_id: dict[int, list[RowMapping]] = defaultdict(list)
    for event in connection.execute(
        select(events).where(events.c.owner_team_id == owner, events.c.clip_id.in_(ids))
    ).mappings():
        by_id[event["clip_id"]].append(event)
    coverages = dict(
        connection.execute(
            select(streams.c.clip_id, streams.c.coverage).where(
                streams.c.owner_team_id == owner,
                streams.c.clip_id.in_(ids),
                streams.c.source_kind == "annotation",
            )
        )
        .tuples()
        .all()
    )
    for row in stored_clips:
        key, pk = row["clip_id"], row["id"]
        wanted = {
            event.source_event_id: tuple(
                getattr(event, name) for name in _CONTACT_FIELDS
            )
            for event in labels[key].events
        }
        database = {
            event["source_event_id"]: tuple(event[name] for name in _CONTACT_FIELDS)
            for event in by_id[pk]
        }
        if database != wanted or coverages.get(pk) != [
            [int(start), int(stop)]
            for start, stop in coverage_intervals(labels[key].coverage)
        ]:
            raise ValueError(
                f"{key}: stored contacts or their coverage differ from the edited input"
            )
    return by_id


def _write_s3(
    connection: Connection,
    owner: int,
    rows: list[RowMapping],
    identities: IdentityInputs,
) -> None:
    loaded = []
    for row in rows:
        key = row["clip_id"]
        native = identities.benchmark.clips[key]
        native.validate_ingest(row)
        cached = identities.observations[key]
        loaded.append(
            _Clip(
                row,
                cached.scene,
                _native_identity_source(row, native, identities.benchmark),
                cached.identities,
                cached.spans,
                {},
                [],
            )
        )
    partitions = {
        span.partition(clip.identities)
        for clip in loaded
        for span in clip.spans
        if not span.reason
    }
    resolution = resolve_teams(partitions, ())
    ids = [row["id"] for row in rows]
    old_maps = _group_rows(
        [
            row
            for row in _owned_rows(
                connection, "player_identity_maps", owner, "clip_id", ids
            )
            if row["mapping_version"] == MAPPING_VERSION
        ],
        "clip_id",
    )
    old_pairs = _group_rows(
        [
            row
            for row in _owned_rows(
                connection, "team_pair_assignments", owner, "clip_id", ids
            )
            if row["assignment_version"] == ASSIGNMENT_VERSION
        ],
        "clip_id",
    )
    for clip in loaded:
        _write_clip(
            connection,
            clip,
            resolution,
            old_maps[clip.row["id"]],
            old_pairs[clip.row["id"]],
        )


def write_statistics(
    engine: Engine,
    owner: int,
    scope: Row,
    observed: MeijiObservations,
    players: PlayerWindows,
    identities: IdentityInputs,
    *,
    estimator: str | None,
    observation_sha256: str | None,
) -> tuple[Row, Row]:
    labels = {row.clip_id: row for row in observed.release.clips}
    tracks = {row.clip_id: row.track for row in observed.match.clips}
    scenes = {row.timeline.clip_id: row.scene for row in players.windows}
    match = scope["match_context_id"]
    table = _TABLES["clips"]
    with engine.begin() as connection:
        run, geometry_rows = _run_scope(connection, owner, scope["ingest_run_id"])
        if (
            run["summary_json"]["input_mode"] != ANNOTATED_SEQUENCE
            or run["summary_json"]["identity_condition"] != "match_default"
            or run["summary_json"].get("comparison_estimator") != estimator
            or run["v4_manifest_sha256"] != V6_MANIFEST
        ):
            raise ValueError("Expected the requested C21 annotated sequence scope")
        seq = _TABLES["match_sequence_runs"]
        pins = connection.execute(
            select(seq.c.input_pins).where(
                seq.c.id == scope["sequence_run_id"],
                seq.c.owner_team_id == owner,
                seq.c.match_context_id == match,
            )
        ).scalar_one()
        if pins.get("comparison_observation_sha256") != observation_sha256:
            raise ValueError(
                "The stored comparison used a different edited observation input"
            )
        stored = list(
            connection.execute(
                select(table)
                .where(
                    table.c.owner_team_id == owner, table.c.match_context_id == match
                )
                .order_by(table.c.global_start_sec, table.c.id)
            ).mappings()
        )
        if {row["clip_id"] for row in stored} != labels.keys():
            raise ValueError("The stored C21 scope does not contain the full match")
        events = _db_contacts(connection, owner, stored, labels)
        hitter_rows, geometry = [], []
        for row in stored:
            key = row["clip_id"]
            label = labels[key]
            native = identities.benchmark.clips[key]
            native.validate_ingest(row)
            track = tracks[key]
            shot_rows = {
                event["source_event_id"]: event
                for event in events[row["id"]]
                if event["kind"] == "shot" and event["adopted_in_v4"]
            }
            shots = [
                V4Shot(
                    event.source_event_id,
                    event.frame,
                    event.subtype,
                    event.status,
                    event.frame_uncertainty,
                    event.court_side,
                )
                for event in label.events
                if event.kind == "shot" and event.adopted_in_v4
            ]
            scene = replace(scenes[key], ball=track.positions, ball_valid=track.valid)
            hitter_rows.extend(
                _rows_from_scene(native, scene, shots, shot_rows, owner, V6_MANIFEST)
            )
            geometry.append(
                GeometryClip(
                    key,
                    label.split,
                    native.scene.sha256,
                    native.annotation_sha256,
                    native.component.sha256,
                    track,
                    oracle_events(label),
                    "doubles",
                    native,
                )
            )
        _upsert(connection, hitter_rows)
        _persist_run(
            connection,
            geometry_rows,
            geometry,
            owner_team_id=owner,
            manifest_sha256=V6_MANIFEST,
            profile=None,
            overrides=None,
        )
        _write_s3(connection, owner, stored, identities)
        fingerprints = read_stream_fingerprints(
            connection, match_context_id=match, owner_team_id=owner
        )
    result = generate_statistics(
        engine,
        match_context_id=match,
        owner_team_id=owner,
        manifest_sha256=V6_MANIFEST,
        identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE,
        comparison_estimator=estimator,
    )
    return result, {
        "stored_observation_sha256": pins.get("comparison_observation_sha256"),
        "verified_observation_contents_sha256": digest_json(
            observation_fingerprint(observed)
        ),
        "stream_and_membership_sha256": digest_json(sorted(fingerprints.values())),
        "statistics_generation": result["generation"],
        "cells": len(result["metric_snapshots"]),
    }
