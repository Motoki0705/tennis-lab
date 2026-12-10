"""Read player observations without adopting their A/B assignment."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.player_observations.candidates import SCHEMA
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.tennis_scoring import CourtEnd

RosterSpan = tuple[str, int, int]


@dataclass(frozen=True, slots=True)
class Candidate:
    value: str | int
    confidence: float
    roster_span: RosterSpan | None = None


@dataclass(frozen=True, slots=True)
class PlayerAttempt:
    fields: dict[str, Candidate]
    holds: tuple[str, ...] = ()
    return_event: str | None = None


@dataclass(frozen=True, slots=True)
class PlayerEvidence:
    """Pair labels are the world ends occupied by the pairs at the opening."""

    slots: dict[str, tuple[CourtEnd, int]]
    attempts: dict[tuple[str, str], PlayerAttempt]
    point_flags: dict[str, tuple[str, ...]]


def load_player_evidence(
    path: Path,
    sha256: str,
    observed: MatchInput,
    *,
    dataset: str,
    video: str,
    manifest: str,
    sums: str,
    condition: str,
) -> PlayerEvidence:
    return project_player_evidence(
        read_pinned_json(path, sha256),
        observed,
        dataset=dataset,
        video=video,
        manifest=manifest,
        sums=sums,
        condition=condition,
    )


def _attempt_fields(
    clip_id: str, row: dict[str, Any], pair_ends: dict[str, CourtEnd]
) -> PlayerAttempt:
    fields = {}
    holds = set()
    for key in (
        "server_player",
        "server_team",
        "serve_end",
        "service_court",
        "receiver",
        "team_a_end",
        "team_b_end",
    ):
        item = row["observations"][key]
        status = item["status"]
        if status in ("missing", "ambiguous"):
            holds.update(item["reasons"])
            continue
        if status != "resolved" or len(item["candidates"]) != 1:
            raise ValueError(f"Invalid player observation status for {key}")
        [estimate] = item["candidates"]
        value, confidence = estimate["value"], estimate["confidence"]
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            raise ValueError(f"Invalid player observation value for {key}")
        if not isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(f"Invalid player observation confidence for {key}")
        roster_span = None
        if key == "server_team":
            if not isinstance(value, str) or value not in pair_ends:
                raise ValueError("Invalid serving pair label")
            key, value = "server_pair", pair_ends[value]
        elif key in ("team_a_end", "team_b_end"):
            [ref] = estimate["evidence"]
            roster = row["evidence"][ref]
            start, stop = roster["span"]
            if (
                roster["method"] != "s3_stable_roster"
                or type(start) is not int
                or type(stop) is not int
                or not 0 <= start <= row["frame"] < stop
            ):
                raise ValueError(f"{clip_id}: invalid S3 provenance for {key}")
            roster_span = (clip_id, start, stop)
            key = f"pair_end_{pair_ends[key[5].upper()]}"
        fields[key] = Candidate(value, float(confidence), roster_span)
    return PlayerAttempt(fields, tuple(sorted(holds)), row["return_event_id"])


def project_player_evidence(
    document: dict[str, Any],
    observed: MatchInput,
    *,
    dataset: str,
    video: str,
    manifest: str,
    sums: str,
    condition: str,
) -> PlayerEvidence:
    identity = document["identity"]
    pins = document["input_sha256"]
    if (
        document["schema"] != SCHEMA
        or document.get("schema_version") != 1
        or document["dataset_id"] != dataset
        or document["video_id"] != video
        or pins["match_manifest"] != manifest
        or pins["match_checksums"] != sums
        or identity["condition"] != condition
        or not identity["scope"] == dataset == video
        or (condition, identity["source"])
        not in (("gt_id", "annotation"), ("match_default", "auto_link"))
    ):
        raise ValueError(
            "Player observations disagree with the frozen input or ID condition"
        )
    end = document["settings"]["opening_a_end"]
    if type(end) is not int or end not in (-1, 1):
        raise ValueError("Player observations need a valid pair-label convention")
    pair_ends: dict[str, CourtEnd] = {
        "A": 1 if end == 1 else -1,
        "B": -1 if end == 1 else 1,
    }
    teams = document["teams_by_player"]
    if set(teams) - set(identity["registry_ids"]) or set(teams.values()) - {"A", "B"}:
        raise ValueError("Player observations contain an unregistered pair member")
    players_per_side = 1 if observed.setup.discipline == "singles" else 2
    slots = {}
    for team, pair in pair_ends.items():
        players = sorted(gid for gid, label in teams.items() if label == team)
        if len(players) == players_per_side:
            slots.update({gid: (pair, slot) for slot, gid in enumerate(players)})
        elif players:
            raise ValueError("The opening roster size disagrees with the match discipline")

    if [row["clip_id"] for row in document["points"]] != [
        clip.clip_id for clip in observed.clips
    ]:
        raise ValueError("Player observations must cover the same chronological clips")
    attempts = {}
    flags = {}
    for row, clip in zip(document["points"], observed.clips, strict=True):
        if (
            row["point_key"] != "point"
            or row["fps"] != clip.track.fps
            or row["num_frames"] != len(clip.track.valid)
            or row["source_start_sec"] != clip.source_start_s
            or row["source_end_sec"] != clip.source_end_s
        ):
            raise ValueError(f"{clip.clip_id}: player observation timeline differs")
        events = {event.source_event_id: event for event in clip.events}
        for attempt in row["attempts"]:
            key = clip.clip_id, attempt["source_event_id"]
            event = events.get(key[1])
            if (
                key in attempts
                or event is None
                or event.subtype not in SERVE_SUBTYPES
                or event.frame != attempt["frame"]
                or event.status != attempt["event_status"]
                or event.subtype != attempt["event_subtype"]
                or (
                    attempt["return_event_id"] is not None
                    and attempt["return_event_id"] not in events
                )
            ):
                raise ValueError(f"{key}: player observation has no matching contact")
            attempts[key] = _attempt_fields(clip.clip_id, attempt, pair_ends)
        flags[clip.clip_id] = tuple(row["point_flags"])
    return PlayerEvidence(slots, attempts, flags)
