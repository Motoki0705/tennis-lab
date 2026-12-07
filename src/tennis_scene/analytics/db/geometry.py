"""Persist S4 evidence against the pinned release of an ingest run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from math import isclose
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, RowMapping, Table, delete, select, update
from sqlalchemy.dialects.postgresql import insert

from src.tennis_scene.analytics import geometry_v4
from src.tennis_scene.analytics.db.models import (
    VISIBILITIES,
    BallEvent,
    Clip,
    IngestRun,
    MatchContext,
    Point,
    ShotGeometryFeature,
)
from src.tennis_scene.analytics.db.models import (
    CourtNetProfile as ProfileModel,
)
from src.tennis_scene.analytics.db.models import (
    FlightArc as ArcModel,
)
from src.tennis_scene.analytics.db.models import (
    NetPlaneCrossing as CrossingModel,
)
from src.tennis_scene.analytics.geometry import (
    BIN_VERSION,
    DEFINITION_VERSION,
    READABLE_DEFINITION_VERSIONS,
    TIMING_COMPARISON,
    BallTrajectory,
    FlightArc,
    GeometryEvent,
    GeometryResult,
    MatchFormat,
    NetPlaneCrossing,
    ShotGeometry,
    extract_geometry,
)
from src.tennis_scene.analytics.geometry_v4 import GeometryClip
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.ingest.v4_reader import validate_annotation_coverage
from src.tennis_scene.analytics.profiles import CourtNetProfile, resolve_profile

_S4_DEFINITIONS = ("s4_geometry.v1", *READABLE_DEFINITION_VERSIONS)


def _adds_timing_comparison(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """Allow a retry to add diagnostics while preserving the saved result and row ID."""
    comparable = current.copy()
    for field in ("contact", "first_bounce_evidence"):
        if (
            isinstance(current.get(field), dict)
            and isinstance(before := previous.get(field), dict)
            and TIMING_COMPARISON not in before
        ):
            comparable[field] = {
                key: value for key, value in current[field].items() if key != TIMING_COMPARISON
            }
    return comparable == previous


def _write_once(
    connection: Connection, table: Table, keys: tuple[str, ...], values: dict[str, Any]
) -> int:
    """Retry on the same unique key only when the evidence agrees."""
    statement = (
        insert(table)
        .values(**values)
        .on_conflict_do_nothing(index_elements=[table.c[key] for key in keys])
        .returning(table.c.id)
    )
    created = connection.execute(statement).scalar_one_or_none()
    if created is not None:
        return int(created)

    predicate = [table.c[key] == values[key] for key in keys]
    existing = connection.execute(select(table).where(*predicate)).mappings().one()
    differences = sorted(key for key, value in values.items() if existing[key] != value)
    if (
        table is ShotGeometryFeature.__table__
        and differences == ["quality_json"]
        and _adds_timing_comparison(existing["quality_json"], values["quality_json"])
    ):
        connection.execute(
            update(table).where(table.c.id == existing["id"]).values(quality_json=values["quality_json"])
        )
        differences = []
    if differences:
        raise ValueError(
            f"Conflicting {table.name} evidence for {dict((key, values[key]) for key in keys)} "
            f"in {', '.join(differences)}"
        )
    return int(existing["id"])


def save_court_net_profile(
    connection: Connection,
    owner_team_id: int,
    profile: CourtNetProfile,
) -> int:
    return _write_once(
        connection,
        ProfileModel.__table__,
        ("owner_team_id", "profile_key"),
        {"owner_team_id": owner_team_id, **profile.to_record()},
    )


def _reconcile_events(
    connection: Connection,
    *,
    owner_team_id: int,
    clip_db_id: int,
    clip: GeometryClip,
) -> tuple[tuple[GeometryEvent, ...], dict[str, int], list[str]]:
    event_table, points = BallEvent.__table__, Point.__table__
    rows = (
        connection.execute(
            select(event_table, points.c.end_frame.label("point_end_frame"))
            .outerjoin(
                points,
                (event_table.c.owner_team_id == points.c.owner_team_id)
                & (event_table.c.clip_id == points.c.clip_id)
                & (event_table.c.point_id == points.c.id),
            )
            .where(
                event_table.c.owner_team_id == owner_team_id,
                event_table.c.clip_id == clip_db_id,
                event_table.c.adopted_in_v4.is_not(None),
            )
        )
        .mappings()
        .all()
    )
    by_id = {row["source_event_id"]: row for row in rows}
    if set(by_id) != {event.source_event_id for event in clip.events}:
        raise ValueError(
            f"Release event IDs differ from the ingested events for {clip.clip_id}"
        )
    events = []
    for event in clip.events:
        row = by_id[event.source_event_id]
        expected = (
            event.frame,
            event.kind,
            event.subtype,
            event.status,
            event.court_side,
            event.frame_uncertainty,
            event.excluded_reason is None,
            event.excluded_reason,
        )
        actual = (
            row["frame"],
            row["kind"],
            row["subtype"],
            row["status"],
            row["court_side"] or 0,
            row["frame_uncertainty"],
            row["adopted_in_v4"],
            row["excluded_reason"],
        )
        provenance = row["provenance_json"]
        if (
            expected != actual
            or not isclose(
                event.frame / clip.trajectory.fps,
                row["time_s"],
                rel_tol=0,
                abs_tol=1e-9,
            )
            or (
                "event_component_sha256" in provenance
                and provenance["event_component_sha256"] != clip.component_sha256
            )
        ):
            raise ValueError(
                f"Release event evidence differs for {clip.clip_id}/{event.source_event_id}"
            )
        events.append(
            replace(
                event,
                in_point=row["in_point"],
                point_id=row["point_id"],
                point_end_frame=row["point_end_frame"] if row["in_point"] else None,
            )
        )
    return (
        tuple(events),
        {key: row["id"] for key, row in by_id.items()},
        [row["visibility"] for row in rows],
    )


def _arc_record(arc: FlightArc, event_ids: Mapping[str, int]) -> dict[str, Any]:
    start, end, shot = arc.start_event, arc.end_event, arc.shot_event
    boundary_point = (
        start.point_id
        if start is not None
        and end is not None
        and start.in_point
        and end.in_point
        and start.point_id == end.point_id
        else None
    )
    return {
        "arc_index": arc.arc_index,
        "point_id": shot.point_id if shot is not None else boundary_point,
        "shot_event_id": None if shot is None else event_ids[shot.source_event_id],
        "start_event_id": None if start is None else event_ids[start.source_event_id],
        "end_event_id": None if end is None else event_ids[end.source_event_id],
        "start_frame": arc.start_frame,
        "end_frame": arc.end_frame,
        "valid_frame_count": arc.valid_frame_count,
        "total_frame_count": arc.total_frame_count,
        "source_kind": arc.source_kind,
    }


def _crossing_record(crossing: NetPlaneCrossing) -> dict[str, Any]:
    record = asdict(crossing)
    del record["arc_index"]
    record["used_frames_json"] = list(record.pop("used_frames"))
    return record


def _shot_record(shot: ShotGeometry, fps: float) -> dict[str, Any]:
    contact = shot.contact_position.xyz if shot.contact_position else (None, None, None)
    landing = shot.landing
    bounce = landing.bounce_event
    point = landing.position.xyz if landing.position else (None, None, None)
    return {
        "definition_version": DEFINITION_VERSION,
        "contact_frame": shot.shot_event.frame,
        "contact_time_s": shot.contact_time_s,
        "contact_frame_uncertainty": shot.shot_event.frame_uncertainty,
        "contact_x_m": contact[0],
        "contact_y_m": contact[1],
        "contact_z_m": contact[2],
        "contact_height_m": shot.contact_height_m,
        "incoming_speed_mps": None
        if shot.incoming is None
        else shot.incoming.speed_mps,
        "outgoing_speed_mps": None
        if shot.outgoing is None
        else shot.outgoing.speed_mps,
        "outgoing_heading_rad": shot.outgoing_heading_rad,
        "speed_method": "local_drag_flight_fit" if shot.incoming or shot.outgoing else None,
        "speed_window_frames": {
            "incoming": [] if shot.incoming is None else list(shot.incoming.frames),
            "outgoing": [] if shot.outgoing is None else list(shot.outgoing.frames),
        },
        "first_bounce_frame": None if bounce is None else bounce.frame,
        "first_bounce_time_s": (
            None if landing.position is None else landing.position.fit.fractional_frame / fps
        ),
        "first_bounce_x_m": point[0],
        "first_bounce_y_m": point[1],
        "first_bounce_z_m": point[2],
        "landing_depth_m": landing.depth_m,
        "landing_lane": landing.lane,
        "landing_course": landing.course,
        "line_margin_m": landing.line_margin_m,
        "landing_result": landing.result,
        "landing_source_kind": None
        if landing.position is None
        else landing.position.source_kind,
        "landing_missing_reason": landing.missing_reason,
        "bin_version": BIN_VERSION,
        "bins_json": shot.bins,
    }


def _profile_for_clip(
    connection: Connection,
    *,
    owner_team_id: int,
    clip_record: Mapping[str, Any],
    profile: CourtNetProfile | None,
    overrides: dict[str, Any] | None,
) -> tuple[CourtNetProfile, int, str]:
    sport = clip_record["sport_type"]
    profile_id = clip_record["court_net_profile_id"]
    if profile is not None or overrides is not None or profile_id is None:
        if profile is None:
            profile = resolve_profile(
                dataset_id=clip_record["dataset_id"],
                sport_type=sport,
                overrides=overrides,
            )
        if profile.sport_type != sport:
            raise ValueError(
                f"Profile sport differs from the ingested match for {clip_record['clip_id']}"
            )
        profile_id = save_court_net_profile(connection, owner_team_id, profile)

    table = ProfileModel.__table__
    row = (
        connection.execute(
            select(table)
            .where(table.c.owner_team_id == owner_team_id, table.c.id == profile_id)
            .with_for_update(read=True)
        )
        .mappings()
        .one()
    )
    selected = profile if profile is not None else CourtNetProfile.from_record(row)
    return selected, int(profile_id), str(row["visibility"])


def _refresh_derived_rows(
    connection: Connection,
    *,
    owner_team_id: int,
    clip_db_id: int,
    profile_id: int,
    evidence: Mapping[str, int | str],
) -> None:
    """Replace an owned S4 derivation while the clip row is locked."""
    arcs, crossings, shots = (
        ArcModel.__table__,
        CrossingModel.__table__,
        ShotGeometryFeature.__table__,
    )
    arc_scope = (arcs.c.owner_team_id == owner_team_id, arcs.c.clip_id == clip_db_id)
    qualities = (
        connection.execute(select(arcs.c.quality_json).where(*arc_scope))
        .scalars()
        .all()
    )
    crossing_scope = (
        crossings.c.owner_team_id == owner_team_id,
        crossings.c.clip_id == clip_db_id,
    )
    shot_scope = (
        shots.c.owner_team_id == owner_team_id,
        shots.c.clip_id == clip_db_id,
        shots.c.definition_version.in_(_S4_DEFINITIONS),
    )
    # Both derived tables carry the release, scene and component pins.
    source = {
        key: value for key, value in evidence.items() if key != "definition_version"
    }
    if any(
        not isinstance(quality, dict)
        or quality.get("definition_version") not in _S4_DEFINITIONS
        or any(quality.get(key) != value for key, value in source.items())
        for quality in qualities
    ):
        raise ValueError(
            f"Conflicting flight_arcs source evidence for clip {clip_db_id}"
        )
    for quality in connection.execute(
        select(shots.c.quality_json).where(*shot_scope)
    ).scalars():
        if not isinstance(quality, dict) or any(
            quality.get(key) != value for key, value in source.items()
        ):
            raise ValueError(
                f"Conflicting shot geometry source evidence for clip {clip_db_id}"
            )
    if not qualities:
        return
    stale_definition = any(
        quality["definition_version"] != DEFINITION_VERSION for quality in qualities
    )
    if not stale_definition:
        previous_profiles = connection.execute(
            select(crossings.c.court_net_profile_id)
            .where(*crossing_scope)
            .union(select(shots.c.profile_id).where(*shot_scope))
        ).scalars()
        if all(previous == profile_id for previous in previous_profiles):
            return

    connection.execute(delete(crossings).where(*crossing_scope))
    connection.execute(delete(shots).where(*shot_scope))
    if stale_definition:
        connection.execute(delete(arcs).where(*arc_scope))


def _persist_clip(
    connection: Connection,
    *,
    owner_team_id: int,
    clip_db_id: int,
    clip: GeometryClip,
    profile: CourtNetProfile | None,
    overrides: dict[str, Any] | None,
    manifest_sha256: str,
) -> GeometryResult:
    clips, matches = Clip.__table__, MatchContext.__table__
    record = (
        connection.execute(
            select(
                clips,
                matches.c.dataset_id,
                matches.c.sport_type,
                matches.c.court_net_profile_id,
                matches.c.visibility.label("match_visibility"),
            )
            .join(
                matches,
                (clips.c.owner_team_id == matches.c.owner_team_id)
                & (clips.c.match_context_id == matches.c.id),
            )
            .where(clips.c.owner_team_id == owner_team_id, clips.c.id == clip_db_id)
            .with_for_update(of=(clips, matches))
        )
        .mappings()
        .one()
    )
    if (
        record["clip_id"],
        record["scene_schema_version"],
        record["split"],
        record["scene_npz_sha256"],
        record["annotation_sha256"],
        record["num_frames"],
        record["fps"],
    ) != (
        clip.clip_id,
        clip.scene_schema_version,
        clip.split,
        clip.scene_npz_sha256,
        clip.annotation_sha256,
        len(clip.trajectory.valid),
        clip.trajectory.fps,
    ):
        raise ValueError(
            f"Release clip identity or timebase differs for {clip.clip_id}"
        )
    if clip.native_clip is not None:
        clip.native_clip.validate_ingest(record)
        coverage = clip.trajectory.event_coverage
        assert coverage is not None
        validate_annotation_coverage(
            coverage, record["metadata_json"]["unlabelable_intervals"]
        )
    elif "event_detection" in record["metadata_json"] and (
        record["metadata_json"]["event_detection"]["sha256"] != clip.component_sha256
    ):
        raise ValueError(f"{clip.clip_id}: V4 event component differs from ingest")
    events, event_ids, visibility = _reconcile_events(
        connection,
        owner_team_id=owner_team_id,
        clip_db_id=clip_db_id,
        clip=clip,
    )
    profile, profile_id, profile_visibility = _profile_for_clip(
        connection,
        owner_team_id=owner_team_id,
        clip_record=record,
        profile=profile,
        overrides=overrides,
    )
    result = extract_geometry(
        clip.trajectory, events, profile=profile, match_format=clip.match_format
    )
    common = {
        "owner_team_id": owner_team_id,
        "clip_id": clip_db_id,
        "visibility": min(
            [record["visibility"], record["match_visibility"], *visibility],
            key=VISIBILITIES.index,
        ),
    }
    source: dict[str, int | str] = {
        "manifest_sha256": manifest_sha256,
        "scene_schema_version": clip.scene_schema_version,
        "scene_npz_sha256": clip.scene_npz_sha256,
        "event_detection_sha256": clip.component_sha256,
    }
    _store_geometry_result(
        connection, result, event_ids, common=common, source=source,
        profile_id=profile_id, profile_visibility=profile_visibility,
        profile_source_kind=profile.source_kind, fps=clip.trajectory.fps,
    )
    return result


def _store_geometry_result(
    connection: Connection,
    result: GeometryResult,
    event_ids: Mapping[str, int],
    *,
    common: dict[str, Any],
    source: dict[str, int | str],
    profile_id: int,
    profile_visibility: str,
    profile_source_kind: str,
    fps: float,
) -> None:
    input_evidence = {**source, "definition_version": DEFINITION_VERSION}
    _refresh_derived_rows(
        connection,
        owner_team_id=common["owner_team_id"],
        clip_db_id=common["clip_id"],
        profile_id=profile_id,
        evidence=input_evidence,
    )
    arc_ids = {
        arc.arc_index: _write_once(
            connection,
            ArcModel.__table__,
            ("owner_team_id", "clip_id", "arc_index"),
            {
                **common,
                **_arc_record(arc, event_ids),
                "quality_json": {**arc.quality_record(), **input_evidence},
            },
        )
        for arc in result.arcs
    }
    featured = {
        **common,
        "visibility": min(
            common["visibility"], profile_visibility, key=VISIBILITIES.index
        ),
    }
    for crossing in result.crossings:
        shot = result.arcs[crossing.arc_index].shot_event
        _write_once(
            connection,
            CrossingModel.__table__,
            ("owner_team_id", "flight_arc_id", "crossing_index"),
            {
                **featured,
                **_crossing_record(crossing),
                "flight_arc_id": arc_ids[crossing.arc_index],
                "ball_event_id": None
                if shot is None
                else event_ids[shot.source_event_id],
                "court_net_profile_id": profile_id,
                "profile_source_kind": profile_source_kind,
            },
        )
    for shot_geometry in result.shots:
        _write_once(
            connection,
            ShotGeometryFeature.__table__,
            (
                "owner_team_id",
                "ball_event_id",
                "profile_id",
                "definition_version",
                "bin_version",
            ),
            {
                **featured,
                **_shot_record(shot_geometry, fps),
                "quality_json": {**shot_geometry.quality, **source},
                "profile_id": profile_id,
                "ball_event_id": event_ids[shot_geometry.shot_event.source_event_id],
                "flight_arc_id": arc_ids[shot_geometry.flight_arc_index],
            },
        )



def persist_observed_geometry(
    connection: Connection,
    *,
    clip: Mapping[str, Any],
    manifest_sha256: str,
    trajectory: BallTrajectory,
    events: tuple[GeometryEvent, ...],
    event_ids: Mapping[str, int],
    profile: CourtNetProfile,
    profile_id: int,
    match_format: MatchFormat,
) -> None:
    """Use the same S4 writer with contacts selected from an observation stream."""
    result = extract_geometry(trajectory, events, profile=profile, match_format=match_format)
    _store_geometry_result(
        connection, result, event_ids,
        common={"owner_team_id": clip["owner_team_id"], "clip_id": clip["id"], "visibility": clip["visibility"]},
        source=geometry_v4.geometry_provenance(clip, manifest_sha256),
        profile_id=profile_id, profile_visibility="team",
        profile_source_kind=profile.source_kind, fps=trajectory.fps,
    )


def _run_scope(
    connection: Connection,
    owner_team_id: int,
    ingest_run_id: int,
) -> tuple[RowMapping, list[RowMapping]]:
    runs, matches, table = IngestRun.__table__, MatchContext.__table__, Clip.__table__
    run = (
        connection.execute(
            select(runs)
            .where(runs.c.owner_team_id == owner_team_id, runs.c.id == ingest_run_id)
            .with_for_update()
        )
        .mappings()
        .one_or_none()
    )
    if run is None:
        raise ValueError(
            f"Ingest run {ingest_run_id} was not found for team {owner_team_id}"
        )
    rows = list(
        connection.execute(
            select(table.c.id, table.c.clip_id, table.c.scene_schema_version)
            .join(
                matches,
                (table.c.owner_team_id == matches.c.owner_team_id)
                & (table.c.match_context_id == matches.c.id),
            )
            .where(
                table.c.owner_team_id == owner_team_id,
                matches.c.ingest_run_id == ingest_run_id,
            )
            .order_by(table.c.id)
        ).mappings()
    )
    versions = {row["scene_schema_version"] for row in rows}
    if versions not in ({4}, {5}) or len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError(
            "Geometry requires unique clips with a single supported SceneResult version"
        )
    return run, rows


def _persist_run(
    connection: Connection,
    rows: list[RowMapping],
    clips: Sequence[GeometryClip],
    *,
    owner_team_id: int,
    manifest_sha256: str,
    profile: CourtNetProfile | None,
    overrides: dict[str, Any] | None,
) -> dict[str, GeometryResult]:
    if profile is not None and overrides is not None:
        raise ValueError(
            "Supply either a resolved profile or overrides to the sport default"
        )
    by_name = {clip.clip_id: clip for clip in clips}
    if (
        len(by_name) != len(clips)
        or not {row["clip_id"] for row in rows} <= by_name.keys()
    ):
        raise ValueError("Ingest run clips do not match the pinned geometry inputs")
    with connection.begin_nested():
        return {
            row["clip_id"]: _persist_clip(
                connection,
                owner_team_id=owner_team_id,
                clip_db_id=row["id"],
                clip=by_name[row["clip_id"]],
                profile=profile,
                overrides=overrides,
                manifest_sha256=manifest_sha256,
            )
            for row in rows
        }


def store_geometry(
    connection: Connection,
    benchmark_root: Path,
    *,
    owner_team_id: int,
    ingest_run_id: int,
    manifest_sha256: str | None = None,
    profile: CourtNetProfile | None = None,
    overrides: dict[str, Any] | None = None,
) -> tuple[tuple[GeometryClip, ...], dict[str, GeometryResult]]:
    """Extract from the ingest's own release and write all its clips in one transaction."""
    run, rows = _run_scope(connection, owner_team_id, ingest_run_id)
    if run["summary_json"].get("input_mode") == "auto":
        raise ValueError("Auto geometry is derived from its observation stream at ingest")
    native = rows[0]["scene_schema_version"] == 5
    if native and manifest_sha256 is None:
        raise ValueError(
            "SceneResult v5 geometry requires an explicit --manifest-sha256"
        )
    pin = (
        manifest_sha256
        if manifest_sha256 is not None
        else geometry_v4.MEIJI_V4_MANIFEST_SHA256
    )
    if run["v4_manifest_sha256"] != pin:
        raise ValueError("The geometry manifest SHA-256 must match the ingest run")
    if native:
        benchmark = IdentityBenchmark.load(benchmark_root, pin)
        if benchmark.dataset_id != run["dataset_id"]:
            raise ValueError("Geometry and ingest have different dataset IDs")
        expected = {
            name for name in benchmark.clips if name.split("/")[0] == run["video_id"]
        }
        if expected != {row["clip_id"] for row in rows}:
            raise ValueError("Geometry requires the complete pinned video clip set")
        clips = tuple(
            geometry_v4.read_native_geometry(benchmark.clips[row["clip_id"]])
            for row in rows
        )
    else:
        if run["dataset_id"] != "meiji_4cam":
            raise ValueError("The frozen V4 geometry reader requires Meiji V4")
        clips = geometry_v4.read_frozen_v4(benchmark_root, pin)
    results = _persist_run(
        connection,
        rows,
        clips,
        owner_team_id=owner_team_id,
        manifest_sha256=pin,
        profile=profile,
        overrides=overrides,
    )
    return clips, results


def persist_v4_geometry(
    connection: Connection,
    *,
    owner_team_id: int,
    ingest_run_id: int,
    manifest_sha256: str,
    clips: Sequence[GeometryClip],
    profile: CourtNetProfile | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, GeometryResult]:
    """Write already loaded frozen V4 geometry inputs."""
    run, rows = _run_scope(connection, owner_team_id, ingest_run_id)
    if (
        rows[0]["scene_schema_version"] != 4
        or run["dataset_id"] != "meiji_4cam"
        or run["v4_manifest_sha256"] != manifest_sha256
    ):
        raise ValueError("Ingest run belongs to a different V4 release")
    return _persist_run(
        connection,
        rows,
        clips,
        owner_team_id=owner_team_id,
        manifest_sha256=manifest_sha256,
        profile=profile,
        overrides=overrides,
    )
