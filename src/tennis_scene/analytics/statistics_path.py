"""Read one connected score path for explicit best-estimate statistics."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.tennis_scene.analytics.facts.sequence_path import SelectedPoint
from src.tennis_scene.analytics.metrics import MATCH_SEQUENCE_SOURCE
from src.tennis_scene.analytics.point_outcome.sequence.selection import (
    first_minimum_path,
)
from src.tennis_scene.analytics.statistics_attribution import (
    AttributionReader,
    Row,
    Tables,
)
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput


@dataclass(frozen=True)
class StatisticsPath:
    transitions: tuple[Row, ...]
    by_point: dict[int, SelectedPoint]

    @classmethod
    def select(cls, tables: Tables) -> StatisticsPath:
        """Match each common point to its selected option, including non-scoring gaps in the path."""
        options = {row["id"]: row for row in tables.get("match_sequence_options", ())}
        indices = {key: row["option_index"] for key, row in options.items()}
        path = first_minimum_path(tables.get("match_sequence_transitions", ()), indices)
        choices = {
            indices[edge["option_id"]]: SelectedPoint(edge, options[edge["option_id"]])
            for edge in path if options[edge["option_id"]]["evidence"]["point"]
        }
        points = {}
        for projection in tables.get("match_sequence_points", ()):
            if projection["point_id"] is None or not path:
                continue
            matches = [
                choices[index] for index in projection["evidence"]["option_indices"] if index in choices
            ]
            if len(matches) != 1 or matches[0].option["clip_id"] != projection["clip_id"]:
                raise ValueError("The selected sequence path does not cover a projected point exactly once")
            points[projection["point_id"]] = matches[0]
        return cls(path, points)

    def assign(self, events: list[Row]) -> list[Row]:
        """Link adopted annotations inside the selected point's observation window."""
        members = {
            (selected.option["clip_id"], source): (point_id, selected.transition["id"])
            for point_id, selected in self.by_point.items()
            for source in selected.option["evidence"]["source_event_ids"]
        }
        result = []
        for event in events:
            member = members.get((event["clip_id"], event["source_event_id"]))
            if (
                member is not None and event["point_id"] is None and event["adopted"]
                and event["statistical_eligible"] and event["provenance_json"].get("annotation_in_point")
            ):
                point_id, transition_id = member
                event = {
                    **event, "point_id": point_id, "in_point": True,
                    "assignment_estimate": EstimatedInput(
                        "ball_events", event["id"], "point_id", "point_assignment_unknown",
                        "minimum_rejection_path", {"point_id": point_id, "transition_id": transition_id},
                    ),
                }
            result.append(event)
        return result


def path_estimate(edge: Row, name: str, reason: str) -> EstimatedInput:
    return EstimatedInput(
        "match_sequence_transitions", edge["id"], f"facts/{name}", reason,
        "minimum_rejection_path", edge["facts"][name],
    )


def point_interval(
    point: Row, events: list[Row], *, required_frames: Iterable[int | None] = (),
) -> tuple[Row, EstimatedInput | None]:
    """Fill open ends from ordered annotations without cutting off a cited frame."""
    start, end = point["start_frame"], point["end_frame"]
    if start is not None and end is not None:
        return point, None
    frames = [
        event["frame"] for event in events if event["point_id"] == point["id"]
        and event["in_point"] and event["adopted"] and event["statistical_eligible"]
    ]
    if not frames:
        return point, None
    start = start if start is not None else frames[0]
    end = end if end is not None else frames[-1]
    if start > end or any(frame is None or not start <= frame <= end for frame in required_frames):
        return point, None
    return {**point, "start_frame": start, "end_frame": end}, EstimatedInput(
        "points", point["id"], "contact_bounds", "point_contact_bounds_unconfirmed",
        "annotated_point_interval", [start, end],
    )


def point_on_path(
    point: Row, selected: SelectedPoint, events: list[Row], reader: AttributionReader,
) -> tuple[Row, dict[str, EstimatedInput]]:
    """Fill only open fields, retaining release frames and the original confirmation status."""
    row = point.copy()
    estimates = {}
    edge = selected.transition
    for name, column, reason in (
        ("winner_team", "winner_team", "winner_unknown"),
        ("score_before", "score_before_json", "point_or_value_unobserved"),
        ("score_after", "score_after_json", "point_or_value_unobserved"),
        ("terminal_cause", "terminal_cause", "point_or_value_unobserved"),
    ):
        value = edge["facts"].get(name)
        if row[column] not in (None, "unknown") or value in (None, "unknown"):
            continue
        row[column] = value
        estimates[name] = path_estimate(edge, name, reason)
        if name == "terminal_cause":
            row["terminal_cause_source"] = MATCH_SEQUENCE_SOURCE
    first = next((
        event for event in events if event["kind"] == "shot" and event["point_id"] == point["id"]
        and event["in_point"] and event["adopted"] and event["statistical_eligible"]
    ), None)
    if row["server_team"] is None and first is not None:
        server = reader.shot(first).team
        if server is None and first["court_side"] in (-1, 1) and first["court_side"] == edge["facts"].get("server_side"):
            server = edge["facts"]["server_team"]
        if server is not None:
            row["server_team"] = server
            estimates["server_team"] = EstimatedInput(
                "ball_events", first["id"], "server_team", "server_unknown", "first_contact_side", server,
            )
    if "ledger_score_admitted" in row:
        row["ledger_score_admitted"] = all(
            row[field] is not None for field in ("score_before_json", "score_after_json", "winner_team")
        )
    row, bounds = point_interval(row, events)
    if bounds is not None:
        estimates["bounds"] = bounds
    return row, estimates
