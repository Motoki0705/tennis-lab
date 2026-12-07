"""Resolve score labels from observed anchors within each scored split."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.identity.pairs import TeamAnchor, resolve_teams
from src.utils.tennis_scoring import Side

PairIntervals = Mapping[tuple[int, int], Sequence[Record]]


@dataclass(frozen=True)
class SplitTeams:
    pair_by_team: dict[str, str]
    first_server: Side | None
    anchors: tuple[Record, ...]


def _pair_at_serve(
    pairs: PairIntervals, clip: Record, event: Record, court_side: int
) -> str | None:
    frame, uncertainty = event["frame"], event.get("frame_uncertainty")
    if uncertainty is None:
        return None
    lo = max(0, frame - uncertainty)
    hi = min(clip["num_frames"] - 1, frame + uncertainty)
    keys = {
        key
        for row in pairs.get((clip["id"], court_side), ())
        if row["start_frame"] <= lo <= hi < row["end_frame"]
        and isinstance(key := row["pair_key"], str)
        and key
    }
    if len(keys) == 1:
        return keys.pop()
    return None


def split_team_references(
    truth: Tables, pairs: PairIntervals
) -> dict[tuple[int, str], SplitTeams]:
    # S3 stores a match-wide verdict and a small excerpt of its witnesses.
    # Rebuild from the saved local observations, including conflicting votes.
    clips = {row["id"]: row for row in truth["clips"]}
    points = {
        row["id"]: row
        for row in truth["points"]
        if row["score_status"] == "confirmed"
        and row.get("score_source") == "projects_json"
        and row.get("match_point_key") is not None
        and row.get("server_team") in ("A", "B")
        and row.get("winner_team") in ("A", "B")
    }
    events = {
        row["id"]: row
        for row in truth["ball_events"]
        if row.get("event_source") == "annotation"
        and row.get("adopted_in_v4") is True
        and row.get("in_point") is True
        and row.get("status") == "certain"
        and row.get("subtype") in SERVE_SUBTYPES
        and row.get("court_side") in (-1, 1)
    }
    first_servers = {
        row["id"]: row["first_server"] for row in truth.get("match_contexts", ())
    }
    votes: dict[tuple[int, str], list[TeamAnchor]] = defaultdict(list)
    for attempt in truth.get("serve_attempts", ()):
        point = points.get(attempt["point_id"])
        event = events.get(attempt["ball_event_id"])
        evidence = attempt["evidence_json"]
        if (
            point is None
            or event is None
            or event["point_id"] != point["id"]
            or event["clip_id"] != point["clip_id"]
            or "point_context_reason" not in evidence
            or evidence["point_context_reason"] is not None
        ):
            continue
        clip = clips[event["clip_id"]]
        side = event["court_side"]
        server = _pair_at_serve(pairs, clip, event, side)
        receiver = _pair_at_serve(pairs, clip, event, -side)
        if server is None or receiver is None or server == receiver:
            continue
        team = point["server_team"]
        votes[clip["match_context_id"], clip["split"]].append(
            TeamAnchor(
                (server,),
                (receiver,),
                team,
                {
                    "clip_id": clip["clip_id"],
                    "split": clip["split"],
                    "reference_event_id": event["id"],
                    "source_event_id": event["source_event_id"],
                    "frame": event["frame"],
                    "serve_court_side": side,
                    "point_id": point["id"],
                    "server_team": team,
                    "server_pair": server,
                },
            )
        )
    result = {}
    for (match, split), anchors in votes.items():
        partitions = {
            (anchor.members, anchor.opponent)
            if anchor.members < anchor.opponent
            else (anchor.opponent, anchor.members)
            for anchor in anchors
        }
        resolved = resolve_teams(partitions, tuple(anchors))
        if resolved.teams:
            result[match, split] = SplitTeams(
                {team: pair[0] for pair, team in resolved.teams.items()},
                first_servers.get(match),
                tuple(anchor.evidence for anchor in resolved.anchors),
            )
    return result
