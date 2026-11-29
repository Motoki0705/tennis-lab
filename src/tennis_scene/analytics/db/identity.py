"""Store checked global identity, pair and serve evidence for one ingest run."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, RowMapping, Table, delete, insert, select

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.attribution import hitter_missing_reason
from src.tennis_scene.analytics.identity.benchmark import (
    IdentityBenchmark,
    IdentityClip,
)
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
    MIN_STABLE_SECONDS,
    NET_DEADBAND_M,
    CourtSpan,
    IdentitySpan,
    TeamAnchor,
    TeamResolution,
    identity_spans,
    pair_key,
    resolve_teams,
    stable_court_spans,
)
from src.tennis_scene.analytics.identity.serves import (
    ATTEMPT_SOURCE,
    ATTEMPT_VERSION,
    ServeEvent,
    derive_serve_attempts,
)
from src.tennis_scene.analytics.ingest.v4_reader import SERVE_SUBTYPES
from src.tennis_scene.analytics.metrics import MatchPointId
from src.tennis_scene.clip_studio.project import count_from_dict
from src.tennis_scene.generate_dataset.manifest import split_clip_id
from src.tennis_scene.schema import SceneResult

_TABLES = Base.metadata.tables
Records = list[dict[str, Any]]


@dataclass(frozen=True)
class _Clip:
    row: RowMapping
    scene: SceneResult
    source: dict[str, Any]
    identities: list[IdentitySpan]
    spans: list[CourtSpan]
    events: dict[int, list[RowMapping]]
    points: list[RowMapping]


def _load_clip(
    row: RowMapping,
    clip: IdentityClip,
    benchmark: IdentityBenchmark,
    events: list[RowMapping],
    points: list[RowMapping],
) -> _Clip:
    if (row["split"], row["num_frames"], row["fps"], row["annotation_sha256"]) != (
        clip.split,
        clip.frames,
        clip.fps,
        clip.annotation_sha256,
    ):
        raise ValueError(
            f"{clip.clip_id}: ingest and identity benchmark timeline or annotation mismatch"
        )
    scene, signatures = clip.read_scene(benchmark.sidecars)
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
        if event["adopted_in_v4"] is True
    ]
    if sorted(adopted) != sorted(signatures):
        raise ValueError(
            f"{clip.clip_id}: adopted event IDs or labels differ from the V4 ingest"
        )

    links = benchmark.sidecars.links
    hitter_sources = [
        {
            "scene_npz_sha256": clip.scene.sha256,
            "event_component_sha256": clip.component.sha256,
        }
    ]
    # The identity-only promotion shares the adopted V4 event component
    # (including its player, ball and pose inputs). Rebuilt components require
    # hitter estimates produced from the new export.
    if (
        row["metadata_json"].get("event_detection", {}).get("sha256")
        == clip.component.sha256
    ):
        hitter_sources.append(
            {
                "scene_npz_sha256": row["scene_npz_sha256"],
                "event_component_sha256": clip.component.sha256,
            }
        )
    source = {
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
    by_point = defaultdict(list)
    for event in events:
        if (
            event["adopted_in_v4"]
            and event["in_point"]
            and event["point_id"] is not None
        ):
            by_point[event["point_id"]].append(event)
    identities = identity_spans(scene)
    return _Clip(
        row,
        scene,
        source,
        identities,
        stable_court_spans(scene, identities),
        by_point,
        points,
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
) -> tuple[list[TeamAnchor], Counter[str]]:
    anchors = []
    holds: Counter[str] = Counter()
    for point in clip.points:
        if not _confirmed(point) or point["match_point_key"] is None:
            continue
        for event in _point_events(clip, point):
            if event["subtype"] not in SERVE_SUBTYPES:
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
    """Select one evidence clip per canonical point and retain existing reviews."""
    by_point: dict[MatchPointId, list[tuple[RowMapping, Records]]] = defaultdict(list)
    reasons = {}
    for clip in clips:
        coverage = clip.scene.ball_event_coverage
        assert coverage is not None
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
            derived = derive_serve_attempts(
                [
                    ServeEvent(
                        *(
                            event[field]
                            for field in (
                                "id",
                                "source_event_id",
                                "frame",
                                "kind",
                                "subtype",
                                "status",
                                "court_side",
                            )
                        )
                    )
                    for event in _point_events(clip, point)
                ],
                coverage,
                known_start_frame=point["start_frame"]
                if point["completeness"] in ("complete", "truncated_end")
                else None,
                receiver_won=point["server_team"] != point["winner_team"],
                terminal_cause=point["terminal_cause"],
            )
            by_point[key].append((point, derived))

    result = {}
    for alternatives in by_point.values():

        def priority(item: tuple[RowMapping, Records]) -> tuple[int, int, int, int]:
            point, rows = item
            known_numbers = sum(row["serve_number"] is not None for row in rows)
            known_results = sum(row["result"] != "unknown" for row in rows)
            return (
                int(bool(manual_by_point.get(point["id"]))),
                known_numbers,
                known_results,
                len(rows),
            )

        chosen, rows = max(alternatives, key=priority)
        pid = chosen["id"]
        for alternate, _ in alternatives:
            if alternate["id"] != pid:
                reasons[alternate["id"]] = "canonical_point_attempts_on_another_clip"
        if manual_by_point.get(pid):
            continue
        if not rows:
            reasons[pid] = "no_in_point_serve"
            continue
        result[pid] = [
            {
                **row,
                "clip_id": chosen["clip_id"],
                "point_id": pid,
                "owner_team_id": chosen["owner_team_id"],
                "visibility": chosen["visibility"],
                "evidence_json": {
                    **row["evidence_json"],
                    "match_point_key": chosen["match_point_key"],
                    "projects_json_sha256": run["projects_json_sha256"],
                    "v4_manifest_sha256": run["v4_manifest_sha256"],
                },
            }
            for row in rows
        ]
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


def _mapping_rows(clip: _Clip) -> Records:
    row = clip.row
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
            "evidence_json": {**clip.source, **item.evidence},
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
        sides = (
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
                    "evidence_json": {
                        **clip.source,
                        "global_player_ids": list(members),
                        "pair_missing_reason": reason,
                        "scoring_team_missing_reason": scoring_reason,
                        "players_per_side": clip.scene.metadata["players_per_side"],
                        "root_net_deadband_m": NET_DEADBAND_M,
                        "min_stable_seconds": MIN_STABLE_SECONDS,
                        **resolution.evidence_for(members),
                    },
                }
            )
    return records


def _write_clip(
    connection: Connection,
    clip: _Clip,
    resolution: TeamResolution,
    old_maps: list[RowMapping],
    old_pairs: list[RowMapping],
) -> Records:
    maps, pairs = _TABLES["player_identity_maps"], _TABLES["team_pair_assignments"]
    desired_maps = _mapping_rows(clip)
    if _same_rows(old_maps, desired_maps):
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
        "score_status": (clip.row["metadata_json"].get("clip_studio_score") or {}).get("status"),
        "identity_maps": len(clip.identities),
        "identity_unresolved_intervals": sum(
            i.global_id is None for i in clip.identities
        ),
        "paired_frames": clip.row["num_frames"] - sum(counts.values()),
        "pair_unresolved_frames": dict(counts),
        "anchor_holds": dict(holds),
        "serve_attempts": len(attempts),
        "serve_context_missing_reason": (
            None if any(_confirmed(point) for point in clip.points) else "score_not_confirmed"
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
    benchmark = IdentityBenchmark.load(root, manifest_sha256)
    if run["v4_manifest_sha256"] != benchmark.sidecars.links["base_manifest_sha256"]:
        raise ValueError(
            "Identity links base_manifest_sha256 differs from the V4 ingest run"
        )
    if run["dataset_id"] != benchmark.dataset_id:
        raise ValueError("Identity benchmark dataset differs from the V4 ingest run")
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
    expected = {
        clip_id
        for clip_id in benchmark.clips
        if split_clip_id(clip_id)[0] == run["video_id"]
    }
    if not expected or {row["clip_id"] for row in clip_rows} != expected:
        raise ValueError(
            "Ingest clips differ from the identity benchmark's video inventory"
        )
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
    anchors = []
    anchor_holds = {}
    for clip in loaded:
        observations, holds = _scoring_anchors(clip, match, run, hitters)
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
            if row["assignment_version"] == ASSIGNMENT_VERSION
        ],
        "clip_id",
    )
    attempt_rows = _owned_rows(
        connection, "serve_attempts", owner_team_id, "clip_id", clip_ids
    )
    derived = _group_rows(
        [
            row
            for row in attempt_rows
            if row["source_kind"] == ATTEMPT_SOURCE
            and row["evidence_json"].get("definition_version") == ATTEMPT_VERSION
        ],
        "point_id",
    )
    manual = _group_rows(
        [row for row in attempt_rows if row["source_kind"] == "manual_confirmed"],
        "point_id",
    )
    requested, serve_holds = _serve_rows(loaded, manual, run)

    reports = []
    attempts = _TABLES["serve_attempts"]
    for clip in loaded:
        cid = clip.row["id"]
        pairs = _write_clip(connection, clip, resolution, old_maps[cid], old_pairs[cid])
        current_attempts: list[RowMapping | dict[str, Any]] = []
        for point in clip.points:
            pid = point["id"]
            rows = requested.get(pid, [])
            if not _same_rows(derived[pid], rows):
                _delete_rows(connection, attempts, derived[pid])
                if rows:
                    connection.execute(insert(attempts), rows)
            current_attempts.extend(manual[pid])
            current_attempts.extend(rows)
        reports.append(
            _clip_report(clip, pairs, current_attempts, anchor_holds[cid], serve_holds)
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
