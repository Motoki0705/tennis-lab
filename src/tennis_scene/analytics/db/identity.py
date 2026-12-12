"""Store checked global identity, pair and serve evidence for one ingest run."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Connection,
    RowMapping,
    Table,
    delete,
    func,
    insert,
    select,
    update,
)

from src.tennis_scene.analytics.ball_observation import assembly_observation_pins
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.attribution import hitter_missing_reason
from src.tennis_scene.analytics.identity.benchmark import (
    IdentityBenchmark,
    IdentityClip,
)
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    ASSIGNMENT_VERSIONS,
    MAPPING_VERSION,
    MIN_STABLE_SECONDS,
    NET_DEADBAND_M,
    CourtSpan,
    IdentitySpan,
    TeamAnchor,
    TeamResolution,
    auto_link_spans,
    pair_key,
    resolve_teams,
    sidecar_identity_spans,
    stable_court_spans,
    strict_identity_evidence,
)
from src.tennis_scene.analytics.identity.serve_merge import ServeView, merge_serve_views
from src.tennis_scene.analytics.identity.serves import (
    ATTEMPT_SOURCE,
    ATTEMPT_VERSIONS,
    ServeEvent,
    derive_serve_attempts,
)
from src.tennis_scene.analytics.ingest.annotation import (
    SERVE_SUBTYPES,
    validate_annotation_coverage,
)
from src.tennis_scene.analytics.ingest.supplement import ManualServe
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    MATCH_SEQUENCE_SOURCE,
    MatchPointId,
)
from src.tennis_scene.analytics.player_observations.inputs import FrozenInputs
from src.tennis_scene.human_annotation.project import count_from_dict
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.tennis_scene.schema import SceneResult

_TABLES = Base.metadata.tables
Records = list[dict[str, Any]]


@dataclass(frozen=True)
class _Clip:
    row: Mapping[str, Any]
    scene: SceneResult
    source: dict[str, Any]
    identities: list[IdentitySpan]
    spans: list[CourtSpan]
    events: dict[int, list[RowMapping]]
    points: list[RowMapping]
    outside_events: tuple[RowMapping, ...] = ()
    linked_serve_frames: frozenset[int] = frozenset()


def _native_identity_source(
    row: Mapping[str, Any], clip: IdentityClip, benchmark: IdentityBenchmark
) -> dict[str, Any]:
    links = benchmark.sidecars.links
    hitter_sources = [
        {
            "scene_npz_sha256": clip.scene.sha256,
            "event_component_sha256": clip.component.sha256,
        }
    ]
    # The identity-only promotion shares the adopted event component.
    if row["scene_schema_version"] == 4:
        hitter_sources.append(
            {
                "scene_npz_sha256": row["scene_npz_sha256"],
                "event_component_sha256": clip.component.sha256,
            }
        )
    return {
        "benchmark_manifest_sha256": benchmark.manifest_sha256,
        "base_manifest_sha256": links["base_manifest_sha256"],
        "identity_scope": links["identity_scope"],
        "registry_version": links["registry_version"],
        "source": links["source"],
        "method": links["method"],
        "margin_kind": links["margin_kind"],
        "links_sha256": benchmark.sidecars.links_sha256,
        "registry_sha256": links["identity_registry_sha256"],
        "scene_index_sha256": clip.scene_index.sha256,
        "scene_npz_sha256": clip.scene.sha256,
        "scene_metadata_sha256": clip.metadata.sha256,
        "compatible_hitter_sources": hitter_sources,
    }


def _load_clip(
    row: RowMapping,
    clip: IdentityClip,
    benchmark: IdentityBenchmark,
    events: list[RowMapping],
    points: list[RowMapping],
) -> _Clip:
    clip.validate_ingest(row)
    using_reference = benchmark.sidecars.links["source"] == "annotation"
    scene, signatures = clip.read_scene(benchmark.sidecars, external_auto_link=using_reference)
    coverage = scene.ball_event_coverage
    assert coverage is not None
    try:
        validate_annotation_coverage(
            coverage, row["metadata_json"]["unlabelable_intervals"]
        )
    except ValueError as error:
        raise ValueError(
            f"{clip.clip_id}: identity annotation coverage differs from ingest: {error}"
        ) from error
    adopted = [
        tuple(
            event[name]
            for name in (
                "source_event_id",
                "frame",
                "kind",
                "subtype",
                "status",
                "frame_uncertainty",
                "court_side",
            )
        )
        for event in events
        if event["adopted"] is True
    ]
    if sorted(adopted) != sorted(signatures):
        raise ValueError(
            f"{clip.clip_id}: adopted event IDs or labels differ from the annotated ingest"
        )

    source = _native_identity_source(row, clip, benchmark)
    by_point = defaultdict(list)
    for event in events:
        if (
            statistically_eligible(event)
            and event["in_point"]
            and event["point_id"] is not None
        ):
            by_point[event["point_id"]].append(event)
    assert scene.player_track_ids is not None
    identities = (
        sidecar_identity_spans(clip.clip_id, scene.num_frames, scene.player_track_ids.tolist(), benchmark.sidecars)
        if using_reference else auto_link_spans(clip.clip_id, scene, benchmark.sidecars)
    )
    return _Clip(
        row,
        scene,
        source,
        identities,
        stable_court_spans(scene, identities, bridge_short_gaps=True),
        by_point,
        points,
        tuple(
            event
            for event in events
            if event["event_source"] == "annotation" and event["point_id"] is None
        ),
    )


def _confirmed(point: RowMapping) -> bool:
    return (
        point["score_status"] == "confirmed"
        and point["score_source"] == "projects_json"
        and (point["server_team"] in ("A", "B") and point["winner_team"] in ("A", "B"))
    )


def _point_events(clip: _Clip, point: RowMapping) -> list[RowMapping]:
    start, end = point["start_frame"], point["end_frame"]
    return [
        event
        for event in clip.events[point["id"]]
        if (start is None or event["frame"] >= start)
        and (end is None or event["frame"] <= end)
    ]


def _point_serve_rows(
    clip: _Clip,
    point: RowMapping,
    manual: Sequence[RowMapping] = (),
) -> Records:
    events = _point_events(clip, point)
    if not events:
        return []
    with_context = [(event, False) for event in events]
    for event in clip.outside_events:
        if events[0]["frame"] <= event["frame"] <= events[-1]["frame"]:
            provenance = event["provenance_json"]
            dead_ball = (
                provenance["outside_point_reason"] == "post_service_let_bounce"
                or provenance["event_evidence"]["old_in_point"] is False
            )
            with_context.append((event, dead_ball))
    inputs = [
        ServeEvent(
            event["id"],
            event["source_event_id"],
            event["frame"],
            event["kind"],
            event["subtype"],
            event["status"],
            event["court_side"],
            dead_ball,
        )
        for event, dead_ball in with_context
    ]
    coverage = clip.scene.ball_event_coverage
    assert coverage is not None
    rows: Records = derive_serve_attempts(
        sorted(inputs, key=lambda event: (event.frame, event.source_event_id)),
        coverage,
        known_start_frame=point["start_frame"]
        if point["completeness"] in ("complete", "truncated_end")
        else None,
        receiver_won=point["server_team"] != point["winner_team"],
        terminal_cause=point["terminal_cause"],
        reviews={
            row["ball_event_id"]: ManualServe(
                serve_number=row["serve_number"],
                replay_index=row["replay_index"],
                result=row["result"],
                fault_cause=row["fault_cause"],
                source_event_id=row["evidence_json"].get("source_event_id"),
            )
            for row in manual
            if row["ball_event_id"] is not None
        },
    )
    return rows


def _opening_point(point: RowMapping) -> bool:
    if point["score_before_json"] is None:
        return False
    before = count_from_dict(point["score_before_json"])
    return before.games == before.points == (0, 0) and before.sets in (None, (0, 0))


def _scoring_anchors(
    clip: _Clip,
    match: RowMapping,
    run: RowMapping,
    hitters: dict[int, RowMapping],
    manual_by_point: dict[int, list[RowMapping]] | None = None,
) -> tuple[list[TeamAnchor], Counter[str]]:
    anchors = []
    holds: Counter[str] = Counter()
    for point in clip.points:
        if not _confirmed(point) or point["match_point_key"] is None:
            continue
        contexts = {
            attempt["ball_event_id"]: attempt["evidence_json"]["point_context_reason"]
            for attempt in _point_serve_rows(
                clip, point, (manual_by_point or {}).get(point["id"], ())
            )
        }
        for event in _point_events(clip, point):
            if event["subtype"] not in SERVE_SUBTYPES:
                continue
            if (context := contexts[event["id"]]) is not None:
                holds[context] += 1
                continue
            side, frame = event["court_side"], event["frame"]
            if event["status"] != "certain" or side not in (-1, 1):
                holds["serve_side_unconfirmed"] += 1
                continue
            lo = max(0, frame - event["frame_uncertainty"])
            hi = min(clip.row["num_frames"] - 1, frame + event["frame_uncertainty"])
            span = next(
                (item for item in clip.spans if item.start <= lo and hi < item.end),
                None,
            )
            if span is None or span.reason:
                holds["serve_court_pair_unresolved"] += 1
                continue
            negative, positive = span.members(clip.identities)
            members, opponent = (
                (negative, positive) if side == -1 else (positive, negative)
            )
            server = point["server_team"]
            opening = _opening_point(point)
            conflict = (
                "opening_server_disagrees_with_match"
                if opening and server != match["first_server"]
                else None
            )
            hitter = hitters.get(event["id"])
            hitter_reason = hitter_missing_reason(hitter, clip.source)
            global_hitter_id = None
            if hitter is not None and hitter_reason is None:
                person = next(
                    (
                        item
                        for item in clip.identities
                        if item.track_id == hitter["local_player_id"]
                        and item.local_index == hitter["local_player_index"]
                        and item.start <= frame < item.end
                    ),
                    None,
                )
                if person is None or person.global_id is None:
                    hitter_reason = "serve_hitter_identity_unresolved"
                else:
                    global_hitter_id = person.global_id
                    if global_hitter_id not in members:
                        conflict = "serve_hitter_disagrees_with_annotated_side"
            if conflict:
                holds[conflict] += 1
            anchors.append(
                TeamAnchor(
                    members,
                    opponent,
                    server,
                    {
                        "clip_id": clip.row["clip_id"],
                        "point_id": point["id"],
                        "match_point_key": point["match_point_key"],
                        "ball_event_id": event["id"],
                        "source_event_id": event["source_event_id"],
                        "frame": frame,
                        "projects_json_sha256": run["projects_json_sha256"],
                        "score_before": point["score_before_json"],
                        "server_team": server,
                        "match_first_server": match["first_server"],
                        "opening_point": opening,
                        "match_sides": {
                            "A": match["side_a_name"],
                            "B": match["side_b_name"],
                        },
                        "serve_court_side": side,
                        "serving_members": list(members),
                        "hitter_estimate_id": hitter["id"]
                        if hitter is not None
                        else None,
                        "hitter_global_id": global_hitter_id,
                        "hitter_missing_reason": hitter_reason,
                        "conflict": conflict,
                    },
                    conflict,
                )
            )
    return anchors, holds


def _serve_rows(
    clips: list[_Clip],
    manual_by_point: dict[int, list[RowMapping]],
    run: RowMapping,
) -> tuple[dict[int, Records], dict[int, str]]:
    by_point: dict[MatchPointId, list[ServeView]] = defaultdict(list)
    copies: dict[MatchPointId, list[int]] = defaultdict(list)
    reasons: dict[int, str] = {}
    for clip in clips:
        for point in clip.points:
            pid = point["id"]
            if not _confirmed(point) or point["match_point_key"] is None:
                reasons[pid] = (
                    "point_identity_unresolved"
                    if _confirmed(point)
                    else "score_not_confirmed"
                )
                continue
            key = MatchPointId(point["match_context_id"], point["match_point_key"])
            copies[key].append(pid)
            frames = {
                event["id"]: event["frame"] for event in _point_events(clip, point)
            }
            start, end, fps = (
                clip.row[name] for name in ("global_start_sec", "global_end_sec", "fps")
            )
            for derived in _point_serve_rows(clip, point, manual_by_point.get(pid, ())):
                record = {
                    **derived,
                    "clip_id": point["clip_id"],
                    "point_id": pid,
                    "owner_team_id": point["owner_team_id"],
                    "visibility": point["visibility"],
                    "evidence_json": {
                        **derived["evidence_json"],
                        "match_point_key": point["match_point_key"],
                        "projects_json_sha256": run["projects_json_sha256"],
                        "match_manifest_sha256": run["match_manifest_sha256"],
                    },
                }
                by_point[key].append(
                    ServeView(
                        record,
                        start + frames[record["ball_event_id"]] / fps,
                        start,
                        end,
                        fps,
                    )
                )
            for manual in manual_by_point.get(pid, []):
                frame = frames.get(manual["ball_event_id"])
                by_point[key].append(
                    ServeView(
                        dict(manual),
                        None if frame is None else start + frame / fps,
                        start,
                        end,
                        fps,
                    )
                )

    result: dict[int, Records] = defaultdict(list)
    for key, point_ids in copies.items():
        rows, alignment_holds = merge_serve_views(by_point[key])
        for row in rows:
            local = result[row["point_id"]]
            row["attempt_index"] = len(local)
            local.append(row)
        for pid in point_ids:
            if pid in alignment_holds:
                reasons[pid] = "manual_attempt_alignment_unresolved"
            elif not result[pid]:
                reasons[pid] = (
                    "canonical_point_attempts_on_another_clip"
                    if rows
                    else "no_in_point_serve"
                )
    return result, reasons


def _owned_rows(
    connection: Connection,
    name: str,
    owner: int,
    column: str,
    keys: list[int],
) -> list[RowMapping]:
    table = _TABLES[name]
    return list(
        connection.execute(
            select(table)
            .where(table.c.owner_team_id == owner, table.c[column].in_(keys))
            .order_by(table.c.id)
        ).mappings()
    )


def _group_rows(rows: Sequence[RowMapping], field: str) -> dict[int, list[RowMapping]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    return grouped


def _same_rows(current: list[RowMapping], requested: Records) -> bool:
    return len(current) == len(requested) and all(
        all(old[key] == value for key, value in new.items())
        for old, new in zip(current, requested, strict=True)
    )


def _delete_rows(connection: Connection, table: Table, rows: list[RowMapping]) -> None:
    if rows:
        connection.execute(
            delete(table).where(table.c.id.in_([row["id"] for row in rows]))
        )


def _write_attempts(
    connection: Connection,
    old_derived: list[RowMapping],
    old_manual: list[RowMapping],
    rows: Records,
) -> Sequence[RowMapping | dict[str, Any]]:
    table = _TABLES["serve_attempts"]
    derived = [row for row in rows if "id" not in row]
    reviewed = {row["id"]: row for row in rows if "id" in row}
    changed = [
        (old, reviewed[old["id"]])
        for old in old_manual
        if old["id"] in reviewed
        and any(
            old[key] != reviewed[old["id"]][key]
            for key in ("attempt_index", "evidence_json")
        )
    ]
    rewritten = bool(changed) or not _same_rows(old_derived, derived)
    if rewritten:
        _delete_rows(connection, table, old_derived)
        moved = [
            old for old, new in changed if old["attempt_index"] != new["attempt_index"]
        ]
        if moved:
            # Keep the existing manual IDs while its clip-local order changes.
            offset = max(old["attempt_index"] for old in old_manual) + len(rows) + 1
            connection.execute(
                update(table)
                .where(table.c.id.in_([old["id"] for old in moved]))
                .values(attempt_index=table.c.attempt_index + offset)
            )
        for old, new in changed:
            connection.execute(
                update(table)
                .where(table.c.id == old["id"])
                .values(
                    attempt_index=new["attempt_index"],
                    evidence_json=new["evidence_json"],
                    updated_at=func.now(),
                )
            )
        if derived:
            connection.execute(insert(table), derived)
    return [*(reviewed.get(old["id"], old) for old in old_manual), *derived]


def _mapping_rows(clip: _Clip) -> Records:
    row = clip.row
    # The hitter candidates retain depth but not lateral position. Keep the
    # measured roots at serve frames so a reader can identify the diagonal.
    serves = {
        event["frame"] for events in clip.events.values() for event in events
        if event["subtype"] in SERVE_SUBTYPES
    } | clip.linked_serve_frames
    valid = clip.scene.player_valid
    assert valid is not None
    return [
        {
            "clip_id": row["id"],
            "owner_team_id": row["owner_team_id"],
            "visibility": row["visibility"],
            "local_player_id": item.track_id,
            "global_player_id": item.global_id,
            "start_frame": item.start,
            "end_frame": item.end,
            "mapping_version": MAPPING_VERSION,
            "resolution_status": "resolved"
            if item.global_id is not None
            else "unresolved",
            "source_sha256": clip.source["links_sha256"],
            "evidence_json": {
                **clip.source, **item.evidence,
                "serve_root_xy_m": {
                    str(frame): clip.scene.player_position[item.local_index, frame, :2].tolist()
                    for frame in sorted(serves)
                    if item.start <= frame < item.end and valid[item.local_index, frame]
                },
            },
        }
        for item in clip.identities
    ]


def _pair_rows(
    clip: _Clip, identity_ids: list[int], resolution: TeamResolution
) -> Records:
    records = []
    for span in clip.spans:
        reason = span.reason
        if resolution.reason == "conflicting_match_rosters":
            reason = reason or resolution.reason
        sides: tuple[tuple[int | None, tuple[int, ...]], ...] = (
            ((None, ()),)
            if reason
            else (
                (-1, span.negative_slots),
                (1, span.positive_slots),
            )
        )
        for side, slots in sides:
            members = tuple(
                sorted(
                    gid
                    for i in slots
                    if (gid := clip.identities[i].global_id) is not None
                )
            )
            scoring_team = resolution.teams.get(members)
            scoring_reason = "court_pair_unresolved" if reason else resolution.reason
            evidence = {
                **clip.source,
                "global_player_ids": list(members),
                "pair_missing_reason": reason,
                "scoring_team_missing_reason": scoring_reason,
                "players_per_side": clip.scene.metadata["players_per_side"],
                "root_net_deadband_m": NET_DEADBAND_M,
                "min_stable_seconds": MIN_STABLE_SECONDS,
                **resolution.evidence_for(members),
            }
            if span.bridged_gaps:
                evidence["bridged_gaps"] = [
                    {"start_frame": start, "end_frame": end}
                    for start, end in span.bridged_gaps
                ]
            records.append(
                {
                    "clip_id": clip.row["id"],
                    "owner_team_id": clip.row["owner_team_id"],
                    "visibility": clip.row["visibility"],
                    "start_frame": span.start,
                    "end_frame": span.end,
                    "assignment_version": ASSIGNMENT_VERSION,
                    "first_identity_map_id": identity_ids[slots[0]] if slots else None,
                    "second_identity_map_id": identity_ids[slots[1]]
                    if len(slots) == 2
                    else None,
                    "court_side": side,
                    "pair_key": pair_key(members) if members else None,
                    "scoring_team": scoring_team,
                    "resolution_status": "resolved" if scoring_team else "unresolved",
                    "evidence_json": evidence,
                }
            )
    return records


def _refresh_serve_positions(connection: Connection, old_maps: list[RowMapping], desired: Records) -> bool:
    """Keep map and pair IDs when reprocessing changes only the supplemental coordinates."""
    if len(old_maps) != len(desired):
        return False
    changed = []
    for old, new in zip(old_maps, desired, strict=True):
        if any(old[key] != value for key, value in new.items() if key != "evidence_json"):
            return False
        before, after = old["evidence_json"], new["evidence_json"]
        if strict_identity_evidence(before) != strict_identity_evidence(after):
            return False
        if before != after:
            changed.append((old["id"], after))
    maps = _TABLES["player_identity_maps"]
    for key, evidence in changed:
        connection.execute(update(maps).where(maps.c.id == key).values(evidence_json=evidence, updated_at=func.now()))
    return True


def _write_clip(
    connection: Connection,
    clip: _Clip,
    resolution: TeamResolution,
    old_maps: list[RowMapping],
    old_pairs: list[RowMapping],
) -> Records:
    maps, pairs = _TABLES["player_identity_maps"], _TABLES["team_pair_assignments"]
    desired_maps = _mapping_rows(clip)
    if _refresh_serve_positions(connection, old_maps, desired_maps):
        identity_ids = [row["id"] for row in old_maps]
    else:
        _delete_rows(connection, pairs, old_pairs)
        _delete_rows(connection, maps, old_maps)
        old_pairs = []
        identity_ids = (
            list(
                connection.execute(
                    insert(maps).returning(maps.c.id, sort_by_parameter_order=True),
                    desired_maps,
                ).scalars()
            )
            if desired_maps
            else []
        )
    desired_pairs = _pair_rows(clip, identity_ids, resolution)
    if not _same_rows(old_pairs, desired_pairs):
        _delete_rows(connection, pairs, old_pairs)
        connection.execute(insert(pairs), desired_pairs)
    return desired_pairs


def _clip_report(
    clip: _Clip,
    pairs: Records,
    attempts: Sequence[RowMapping | dict[str, Any]],
    holds: Counter[str],
    attempt_holds: dict[int, str],
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for row in pairs:
        if row["pair_key"] is None:
            counts[row["evidence_json"]["pair_missing_reason"]] += (
                row["end_frame"] - row["start_frame"]
            )
    return {
        "clip_id": clip.row["clip_id"],
        "split": clip.row["split"],
        "frames": clip.row["num_frames"],
        "score_status": (clip.row["metadata_json"].get("human_annotation_score") or {}).get(
            "status"
        ),
        "identity_maps": len(clip.identities),
        "identity_unresolved_intervals": sum(
            i.global_id is None for i in clip.identities
        ),
        "paired_frames": clip.row["num_frames"] - sum(counts.values()),
        "pair_unresolved_frames": dict(counts),
        "anchor_holds": dict(holds),
        "serve_attempts": len(attempts),
        "serve_context_missing_reason": (
            None
            if any(_confirmed(point) for point in clip.points)
            else "score_not_confirmed"
        ),
        "serve_results": dict(Counter(row["result"] for row in attempts)),
        "serve_unknown_results": dict(
            Counter(
                row["evidence_json"].get("result_reason", "manual_unknown")
                for row in attempts
                if row["result"] == "unknown"
            )
        ),
        "serve_unknown_numbers": dict(
            Counter(
                row["evidence_json"].get("number_reason", "manual_unknown")
                for row in attempts
                if row["serve_number"] is None
            )
        ),
        "serve_unknown_replays": dict(
            Counter(
                row["evidence_json"].get("replay_reason", "manual_unknown")
                for row in attempts
                if row["replay_index"] is None
            )
        ),
        "point_attempt_holds": {
            str(point["id"]): attempt_holds[point["id"]]
            for point in clip.points
            if point["id"] in attempt_holds
        },
    }


def store_auto_linked_clips(
    connection: Connection,
    scenes: Sequence[tuple[Mapping[str, Any], SceneResult]],
    sidecars: PlayerIdentitySidecars,
    *,
    manifest_sha256: str,
    team_a_court_side: int | None,
) -> None:
    """Save production auto_link spans with the same S3 pair and attribution layout."""
    # Rule contacts can have no subtype. The stored attempt is the serve link.
    events, attempts = _TABLES["ball_events"], _TABLES["serve_attempts"]
    frames: dict[int, set[int]] = defaultdict(set)
    for cid, frame in connection.execute(
        select(events.c.clip_id, events.c.frame)
        .join(attempts, attempts.c.ball_event_id == events.c.id)
        .where(events.c.clip_id.in_([row["id"] for row, _ in scenes]))
    ):
        frames[cid].add(frame)
    loaded = []
    for row, scene in scenes:
        clip_id = row["clip_id"]
        identities = auto_link_spans(clip_id, scene, sidecars)
        observation_pins = assembly_observation_pins(row["metadata_json"])
        source = {
            "benchmark_manifest_sha256": manifest_sha256,
            "base_manifest_sha256": sidecars.links["base_manifest_sha256"],
            "identity_scope": sidecars.links["identity_scope"],
            "registry_version": sidecars.links["registry_version"],
            "source": "auto_link",
            "method": sidecars.links["method"],
            "margin_kind": sidecars.links["margin_kind"],
            "links_sha256": sidecars.links_sha256,
            "registry_sha256": sidecars.links["identity_registry_sha256"],
            "compatible_hitter_sources": [observation_pins],
        }
        spans = stable_court_spans(scene, identities, bridge_short_gaps=True)
        loaded.append(
            _Clip(row, scene, source, identities, spans, {}, [], linked_serve_frames=frozenset(frames[row["id"]]))
        )

    partitions = {
        span.partition(clip.identities)
        for clip in loaded for span in clip.spans if span.reason is None
    }
    anchors: tuple[TeamAnchor, ...] = ()
    opening = loaded[0]
    if team_a_court_side is not None and (span := opening.spans[0]).reason is None:
        negative, positive = span.members(opening.identities)
        a, b = (negative, positive) if team_a_court_side == -1 else (positive, negative)
        anchors = (TeamAnchor(a, b, "A", {
            "source": "match_settings", "clip_id": opening.row["clip_id"],
            "frame": span.start, "team_a_court_side": team_a_court_side,
        }),)
    resolution = resolve_teams(partitions, anchors)
    for clip in loaded:
        _write_clip(connection, clip, resolution, [], [])


def store_identity(
    connection: Connection,
    root: Path,
    *,
    manifest_sha256: str,
    ingest_run_id: int,
    owner_team_id: int,
) -> dict[str, Any]:
    """Replace this run's S3 evidence atomically, retaining unchanged rows and reviews."""
    run = (
        connection.execute(
            select(_TABLES["ingest_runs"])
            .filter_by(id=ingest_run_id, owner_team_id=owner_team_id)
            .with_for_update()
        )
        .mappings()
        .one_or_none()
    )
    if run is None or run["status"] != "complete":
        raise ValueError(
            f"No complete ingest run {ingest_run_id} for owner team {owner_team_id}"
        )
    if run["summary_json"].get("input_mode") == "auto":
        raise ValueError("Auto identities are supplied by the pinned auto_link sidecars at ingest")
    summary = run["summary_json"]
    mode = summary.get("input_mode", "gt")
    sequence = mode == ANNOTATED_SEQUENCE
    if run["match_manifest_sha256"] != manifest_sha256:
        raise ValueError("Identity manifest SHA-256 must match the ingest run")
    reference = mode == "gt" or sequence and summary["identity_condition"] == "gt_id"
    sidecars = FrozenInputs.read(root, manifest_sha256).identity("gt_id").sidecars if reference else None
    benchmark = IdentityBenchmark.load(root, manifest_sha256, sidecars=sidecars)
    selected_links = summary.get("identity_links_sha256")
    if (sequence or mode == "hybrid") and selected_links != benchmark.sidecars.links_sha256:
        raise ValueError("Identity links differ from the ingest run")
    if run["dataset_id"] != benchmark.dataset_id or run["video_id"] != benchmark.dataset_id:
        raise ValueError("Identity and ingest must belong to the same match")
    match = (
        connection.execute(
            select(_TABLES["match_contexts"]).filter_by(
                ingest_run_id=ingest_run_id, owner_team_id=owner_team_id
            )
        )
        .mappings()
        .one()
    )
    clip_rows = list(
        connection.execute(
            select(_TABLES["clips"])
            .filter_by(match_context_id=match["id"], owner_team_id=owner_team_id)
            .order_by(_TABLES["clips"].c.global_start_sec, _TABLES["clips"].c.id)
        ).mappings()
    )
    if {row["clip_id"] for row in clip_rows} != benchmark.clips.keys():
        raise ValueError("Ingest clips differ from the match identity inventory")
    if {row["scene_schema_version"] for row in clip_rows} != {5}:
        raise ValueError("Ingest requires the adopted scene with player identities")
    clip_ids = [row["id"] for row in clip_rows]
    point_rows = _owned_rows(connection, "points", owner_team_id, "clip_id", clip_ids)
    points = _group_rows(point_rows, "clip_id")
    events = _owned_rows(connection, "ball_events", owner_team_id, "clip_id", clip_ids)
    by_clip = _group_rows(
        sorted(events, key=lambda row: (row["frame"], row["source_event_id"])),
        "clip_id",
    )
    hitters = {
        row["ball_event_id"]: row
        for row in _owned_rows(
            connection,
            "shot_hitter_estimates",
            owner_team_id,
            "ball_event_id",
            [row["id"] for row in events if row["kind"] == "shot"],
        )
        if row["rule_version"] == DEFAULT_THRESHOLDS.rule_version
    }
    loaded = [
        _load_clip(
            row,
            benchmark.clips[row["clip_id"]],
            benchmark,
            by_clip[row["id"]],
            points[row["id"]],
        )
        for row in clip_rows
    ]
    if len({clip.scene.metadata["players_per_side"] for clip in loaded}) != 1:
        raise ValueError("Identity benchmark clips disagree on singles or doubles")
    attempt_rows = _owned_rows(
        connection, "serve_attempts", owner_team_id, "clip_id", clip_ids
    )
    manual = _group_rows(
        [row for row in attempt_rows if row["source_kind"] == "manual_confirmed"],
        "point_id",
    )
    anchors = []
    anchor_holds = {}
    if not sequence:
        for clip in loaded:
            observations, holds = _scoring_anchors(clip, match, run, hitters, manual)
            anchors.extend(observations)
            anchor_holds[clip.row["id"]] = holds
    partitions = {
        span.partition(clip.identities)
        for clip in loaded
        for span in clip.spans
        if not span.reason
    }
    resolution = resolve_teams(partitions, tuple(anchors))

    old_maps = _group_rows(
        [
            row
            for row in _owned_rows(
                connection, "player_identity_maps", owner_team_id, "clip_id", clip_ids
            )
            if row["mapping_version"] == MAPPING_VERSION
        ],
        "clip_id",
    )
    old_pairs = _group_rows(
        [
            row
            for row in _owned_rows(
                connection, "team_pair_assignments", owner_team_id, "clip_id", clip_ids
            )
            if row["assignment_version"] in ASSIGNMENT_VERSIONS
        ],
        "clip_id",
    )
    derived = _group_rows(
        [
            row
            for row in attempt_rows
            if row["source_kind"] == ATTEMPT_SOURCE
            and row["evidence_json"].get("definition_version") in ATTEMPT_VERSIONS
        ],
        "point_id",
    )
    requested, serve_holds = ({}, {}) if sequence else _serve_rows(loaded, manual, run)
    sequence_attempts = _group_rows(
        [row for row in attempt_rows if row["source_kind"] == MATCH_SEQUENCE_SOURCE], "point_id",
    )

    reports = []
    for clip in loaded:
        cid = clip.row["id"]
        pairs = _write_clip(connection, clip, resolution, old_maps[cid], old_pairs[cid])
        current_attempts: list[RowMapping | dict[str, Any]] = []
        for point in clip.points:
            pid = point["id"]
            if sequence:
                current_attempts.extend(sequence_attempts[pid])
            else:
                current_attempts.extend(
                    _write_attempts(connection, derived[pid], manual[pid], requested.get(pid, []))
                )
        reports.append(
            _clip_report(clip, pairs, current_attempts, anchor_holds.get(cid, Counter()), serve_holds)
        )
    return {
        "ingest_run_id": ingest_run_id,
        "match_context_id": match["id"],
        "owner_team_id": owner_team_id,
        "manifest_sha256": manifest_sha256,
        "links_sha256": benchmark.sidecars.links_sha256,
        "source": benchmark.sidecars.links["source"],
        "hitter_rule_version": DEFAULT_THRESHOLDS.rule_version,
        "scoring_teams": {
            pair_key(members): team for members, team in resolution.teams.items()
        },
        "scoring_team_missing_reason": resolution.reason,
        "anchors": [anchor.evidence for anchor in anchors],
        "clips": reports,
    }
