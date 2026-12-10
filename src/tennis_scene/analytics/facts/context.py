"""Resolve subjects and dependencies against the rows in one DB scope."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Chain,
    Decision,
    FactKind,
    FactRecord,
    FactSource,
    FactSubject,
    MissingPrediction,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING

Tables = Mapping[str, Sequence[Record]]


def _event_identities(
    events: Iterable[Record],
    clips: dict[int, Record],
    points: dict[int, Record],
    match_point_keys: Mapping[int, str | None],
) -> dict[int, str]:
    """Match uniquely aligned contacts across overlapping clip timelines."""
    groups: dict[tuple[int, str | None, str], list[Record]] = defaultdict(list)
    for event in events:
        clip = clips[event["clip_id"]]
        point = points.get(event["point_id"])
        # A point with no physical key may only be matched within its own clip.
        key = (
            (match_point_keys[point["id"]] or f"point-row/{point['id']}")
            if point
            else None
        )
        groups[clip["match_context_id"], key, event["kind"]].append(event)

    identities = {}
    for group in groups.values():
        by_id = {event["id"]: event for event in group}
        times = {
            event["id"]: clips[event["clip_id"]]["global_start_sec"]
            + event["frame"] / clips[event["clip_id"]]["fps"]
            for event in group
        }
        ordered = sorted(group, key=lambda event: (times[event["id"]], event["id"]))
        tolerance = max(1 / clips[event["clip_id"]]["fps"] for event in group) + 1e-9
        neighbors: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, event in enumerate(ordered):
            left_id = event["id"]
            left = clips[event["clip_id"]]
            for other in ordered[index + 1 :]:
                right_id = other["id"]
                distance = times[right_id] - times[left_id]
                if distance > tolerance:
                    break
                right = clips[other["clip_id"]]
                if (
                    left["id"] != right["id"]
                    and max(left["global_start_sec"], right["global_start_sec"])
                    < min(left["global_end_sec"], right["global_end_sec"])
                    and distance <= 0.5 / left["fps"] + 0.5 / right["fps"] + 1e-9
                ):
                    neighbors[left_id, right["id"]].append(right_id)
                    neighbors[right_id, left["id"]].append(left_id)
        links: dict[int, set[int]] = defaultdict(set)
        for (left_id, _), choices in neighbors.items():
            if len(choices) == 1:
                [right_id] = choices
                if neighbors[right_id, by_id[left_id]["clip_id"]] == [left_id]:
                    links[left_id].add(right_id)
        unseen = set(by_id)
        while unseen:
            pending = [min(unseen)]
            component: set[int] = set()
            while pending:
                key_id = pending.pop()
                if key_id in unseen:
                    unseen.remove(key_id)
                    component.add(key_id)
                    pending.extend(links[key_id] & unseen)
            unique_views = len({by_id[key]["clip_id"] for key in component}) == len(
                component
            )
            for key_id in component:
                identities[key_id] = (
                    f"event/{min(component) if unique_views else key_id}"
                )
    return identities


class Projection:
    def __init__(self, tables: Tables, *, frozen_policy: bool = False) -> None:
        self.tables = tables
        self.frozen_policy = frozen_policy
        self.clips = {row["id"]: row for row in tables.get("clips", ())}
        self.points = {row["id"]: row for row in tables.get("points", ())}
        reviewed_keys: dict[int, set[str]] = defaultdict(set)
        for label in tables.get("point_outcome_gt_labels", ()):
            binding = label["evidence_json"].get(SEQUENCE_BINDING, {})
            if (
                label["point_id"] is not None
                and binding.get("score") is not None
                and not binding.get("hold_reason")
            ):
                reviewed_keys[label["point_id"]].add(label["match_point_key"])
        self.match_point_keys = {
            point_id: next(iter(reviewed_keys[point_id]))
            if len(reviewed_keys[point_id]) == 1
            else point["match_point_key"]
            for point_id, point in self.points.items()
        }
        self.events = {row["id"]: row for row in tables.get("ball_events", ())}
        self.event_ids = {
            (row["clip_id"], row["source_event_id"]): row["id"]
            for row in self.events.values()
        }
        self.event_identities = _event_identities(
            self.events.values(),
            self.clips,
            self.points,
            self.match_point_keys,
        )
        self.records: dict[str, FactRecord] = {}

    def subject(
        self,
        clip_id: int,
        *,
        frame: int | None,
        end_frame: int | None = None,
        point_id: int | None = None,
        match_point_key: str | None = None,
        event_id: int | None = None,
        attempt_id: int | None = None,
        local_player_id: int | None = None,
        identity_key: str | None = None,
    ) -> FactSubject:
        clip = self.clips[clip_id]
        if point_id is not None:
            match_point_key = self.match_point_keys[point_id] or match_point_key
        match_id = clip["match_context_id"]
        if identity_key is None:
            if event_id is not None:
                identity_key = self.event_identities[event_id]
            elif match_point_key is not None:
                identity_key = f"match/{match_id}/point/{match_point_key}"
            elif point_id is not None:
                identity_key = f"point/{point_id}"
            else:
                raise ValueError("An unlinked fact needs a local identity key")
        return FactSubject(
            match_id,
            clip_id,
            clip["clip_id"],
            clip["split"],
            identity_key,
            frame,
            end_frame,
            point_id,
            match_point_key,
            event_id,
            self.events[event_id]["source_event_id"] if event_id is not None else None,
            attempt_id,
            local_player_id,
        )

    def event_subject(self, event_id: int) -> FactSubject:
        event = self.events[event_id]
        return self.subject(
            event["clip_id"],
            frame=event["frame"],
            point_id=event["point_id"],
            event_id=event_id,
        )

    def add(
        self,
        kind: FactKind,
        subject: FactSubject,
        source: FactSource,
        *,
        value: Any = None,
        prediction: Candidate | None = None,
        candidates: Sequence[Candidate] = (),
        prediction_missing_reason: MissingPrediction = MissingPrediction.NO_CANDIDATE,
        reason: str | None = None,
        excluded: str | None = None,
        dependencies: Iterable[FactRecord] = (),
        blocked_by: Iterable[FactRecord] = (),
        metadata: Record | None = None,
    ) -> FactRecord:
        blockers = tuple(
            sorted(
                {record.id for record in blocked_by if record.decision == Decision.HELD}
            )
        )
        deps = tuple(sorted({record.id for record in dependencies} | set(blockers)))
        if excluded is not None:
            record = FactRecord(
                kind,
                subject,
                source,
                Decision.NOT_APPLICABLE,
                exclusion_reason=excluded,
                dependencies=deps,
                metadata=metadata,
            )
        elif value is not None:
            record = FactRecord(
                kind,
                subject,
                source,
                Decision.CONFIRMED,
                value=value,
                candidates=tuple(candidates),
                dependencies=deps,
                metadata=metadata,
            )
        else:
            record = FactRecord(
                kind,
                subject,
                source,
                Decision.HELD,
                prediction=prediction,
                candidates=tuple(candidates),
                hold_reason=reason,
                hold_origin_missing_reason="source_evidence_unavailable",
                prediction_missing_reason=prediction_missing_reason if prediction is None else None,
                dependencies=deps,
                blocking_dependencies=blockers,
                chain=Chain.INHERITED if blockers else Chain.ROOT,
                metadata=metadata,
            )
        if record.id in self.records:
            raise ValueError(f"Duplicate fact {record.id}")
        self.records[record.id] = record
        return record
