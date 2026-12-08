"""Read C16 court ends for stored points from the exact pinned observations."""

from __future__ import annotations

import re
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from pathlib import Path

from src.tennis_scene.analytics.identity.pairs import pair_key
from src.tennis_scene.analytics.player_observations.candidates import SCHEMA
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.tennis_scoring import Side, other_side, require_side

C16Documents = Mapping[str, Row]
UNREGISTERED_COURT_END_INPUT = "court_end_input_unregistered"


def load_c16_documents(directory: Path) -> dict[str, Row]:
    """Load registered C16 documents, verifying their filename digests."""
    documents: dict[str, Row] = {}
    for path in sorted(directory.glob("*.json")):
        digest = path.stem
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Expected a lowercase SHA-256 filename for {path}")
        document = read_pinned_json(path, digest)
        if (
            not isinstance(document, dict)
            or document.get("schema") != SCHEMA
            or document.get("schema_version") != 1
        ):
            raise ValueError(f"Expected a C16 player observations document at {path}")
        documents[digest] = document
    return documents


@dataclass(frozen=True, slots=True)
class PointEndObservation:
    a_end: int | None
    hold_reason: str | None = None


@dataclass(frozen=True, slots=True)
class CourtEndObservations:
    by_point: dict[int, PointEndObservation] = field(default_factory=dict)
    sides_by_pair: dict[str, Side] = field(default_factory=dict)
    hold_reason: str = "c16_point_unmatched"


def _world_end(value: object) -> int:
    if type(value) is not int or value not in (-1, 1):
        raise ValueError("C16 court end must be -1 or +1")
    return value


def _point_end(row: Row, direction: int) -> PointEndObservation:
    pair = [row["observations"][field] for field in ("team_a_end", "team_b_end")]
    statuses = {estimate["status"] for estimate in pair}
    if not statuses <= {"resolved", "ambiguous", "missing"}:
        raise ValueError("Unknown C16 end observation status")
    if "ambiguous" in statuses:
        return PointEndObservation(None, "c16_end_ambiguous")
    if "missing" in statuses:
        return PointEndObservation(None, "c16_end_missing")
    ends = []
    for estimate in pair:
        [candidate] = estimate["candidates"]
        ends.append(_world_end(candidate["value"]))
    if ends[0] != -ends[1]:
        raise ValueError("Resolved C16 pair ends must be opposite")
    return PointEndObservation(direction * ends[0])


def _alignment(
    settings: Row,
    opening: Row,
    c16_sides: Mapping[str, Side],
    scored_sides: Mapping[str, Set[Side]],
    sequence_points: list[Row],
) -> int | None:
    # C16 labels belong to its opening roster. A scored pair or the same
    # measured opening in a bounded sequence can align those labels to the DB.
    votes = {
        1 if side == c16_sides[pair] else -1
        for pair, known in scored_sides.items()
        if pair in c16_sides
        for side in known
    }
    measured = settings.get("opening_evidence")
    if (
        settings["opening"] == "first_server_a"
        and measured is not None
        and measured["hold_reason"] is None
        and measured["source_event_id"] == opening["source_event_id"]
    ):
        votes.add(_world_end(measured["end"]) * _world_end(opening["team_a_end"]))
    if votes:
        return votes.pop() if len(votes) == 1 else None
    # Legacy leaves A/B unanchored. Use the pinned roster as the display
    # convention only while all persisted initial team and end anchors are empty.
    if (
        settings["opening"] == "unknown"
        and all(
            state["first_server"] is None and state["team_a_end"] is None
            for state in settings["initial"]
        )
        and not any(scored_sides.values())
        and not any(
            point["facts"].get(field, {}).get("confirmed") is not None
            for point in sequence_points
            for field in ("server_team", "winner_team")
        )
    ):
        return 1
    return None


def read_c16_court_ends(
    documents: C16Documents,
    tables: Tables,
    scored_sides: Mapping[str, Set[Side]],
) -> CourtEndObservations:
    """Read resolved C16 evidence at the exact opening serve of a stored point."""
    [run] = tables["match_sequence_runs"]
    [ingest] = tables["ingest_runs"]
    settings, pins = run["settings"], run["input_pins"]
    document = documents.get(pins["c16"])
    if document is None:
        return CourtEndObservations(hold_reason=UNREGISTERED_COURT_END_INPUT)
    identity, input_sha256 = document["identity"], document["input_sha256"]
    if (
        document["schema"] != SCHEMA
        or document.get("schema_version") != 1
        or document["dataset_id"] != ingest["dataset_id"]
        or document["video_id"] != ingest["video_id"]
        or input_sha256["match_manifest"] != pins["reconstruction_manifest_sha256"]
        or input_sha256["match_checksums"] != pins["reconstruction_checksums_sha256"]
        or identity["condition"] != settings["identity"]
    ):
        raise ValueError("C16 court observations disagree with the stored match scope")

    opening = document["opening_anchor"]
    if opening.get("reason") is not None:
        return CourtEndObservations(hold_reason="c16_opening_held")
    if opening["source"] != "operator_opening_team_a_end":
        raise ValueError("Unknown C16 opening anchor source")
    if opening["clip_id"] != document["points"][0]["clip_id"]:
        raise ValueError("The C16 opening anchor must belong to the first clip")
    teams = document["teams_by_player"]
    sides: dict[str, Side] = {}
    for side in ("A", "B"):
        players = tuple(
            sorted(player for player, team in teams.items() if team == side)
        )
        if len(players) != 2:
            raise ValueError("C16 opening roster must contain both pairs")
        sides[pair_key(players)] = require_side(side, "C16 pair side")
    sequence_points = tables["match_sequence_points"]
    direction = _alignment(settings, opening, sides, scored_sides, sequence_points)
    if direction is None:
        return CourtEndObservations(hold_reason="c16_team_alignment_unresolved")

    events = {event["id"]: event for event in tables["ball_events"]}
    clips = {clip["id"]: clip["clip_id"] for clip in tables["clips"]}
    starts = {}
    for point in sequence_points:
        if point["point_id"] is None:
            continue
        event = events[point["anchor_event_id"]]
        key = clips[point["clip_id"]], event["source_event_id"], event["frame"]
        if key in starts:
            raise ValueError("Multiple stored points use the same opening serve")
        starts[key] = point["point_id"]

    by_point = {}
    for row in document["points"]:
        for attempt in row["attempts"]:
            key = row["clip_id"], attempt["source_event_id"], attempt["frame"]
            if key not in starts:
                continue
            point_id = starts[key]
            if point_id in by_point:
                raise ValueError(
                    "Multiple C16 observations match the same stored point"
                )
            by_point[point_id] = _point_end(attempt, direction)
    return CourtEndObservations(
        by_point,
        {
            pair: side if direction == 1 else other_side(side)
            for pair, side in sides.items()
        },
    )
