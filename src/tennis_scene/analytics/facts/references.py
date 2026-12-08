"""Match audit facts to their named references in one pinned timeline."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from src.tennis_scene.analytics.comparison.components import (
    training_identity_assignment,
)
from src.tennis_scene.analytics.comparison.inputs import CONTACT_TOLERANCE_FRAMES
from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.audit import (
    Reference,
    ReferenceStatus,
    Witness,
    choose_reference,
)
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
    FactSource,
    SourceKind,
)
from src.tennis_scene.analytics.facts.reference_points import (
    PointReference,
    point_references,
)
from src.tennis_scene.analytics.facts.reference_teams import (
    SplitTeams,
    split_team_references,
)
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.identity.pairs import pair_key
from src.tennis_scene.analytics.outcome_gt.line_calls import line_call_references
from src.tennis_scene.analytics.outcome_gt.vocabulary import ServeEvidenceBasis
from src.tennis_scene.analytics.sequence_outcomes import (
    FIRST_SERVER_A,
    REVIEW_CONFLICT,
    SEQUENCE_BINDING,
    sequence_reference_count,
    sequence_reference_side,
)
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.visual_labels import VisualLabel
from src.tennis_scene.human_annotation.project import count_from_dict
from src.utils.physics.ball.events import match_event_pairs
from src.utils.tennis_scoring import other_side

CONTACT = "annotated_contact"
HITTER = "visual_hitter"
IDENTITY = "annotation_identity"
SCORE = "projects_json"
OUTCOME = "reviewed_outcome_gt"
LINE_SOURCES = ("gt_terminal_out", "gt_terminal_in", "returned_in", "gt_serve")
REFERENCE_BY_KIND: dict[FactKind, tuple[str, ...]] = {
    FactKind.CONTACT_KIND: (CONTACT,),
    FactKind.CONTACT_SUBTYPE: (CONTACT,),
    FactKind.CONTACT_COURT_SIDE: (CONTACT,),
    FactKind.SHOT_HITTER: (HITTER,),
    FactKind.PLAYER_IDENTITY: (IDENTITY,),
    FactKind.COURT_PAIR: (IDENTITY,),
    FactKind.SCORING_TEAM: (IDENTITY, SCORE),
    FactKind.LANDING_RESULT: LINE_SOURCES,
    FactKind.LANDING_LANE: (),
    FactKind.LANDING_DEPTH: (),
    FactKind.LANDING_COURSE: (),
    FactKind.FIRST_BOUNCE: (),
    FactKind.NET_CROSSING_TIME: (),
    FactKind.PLAYER_POSITION_ZONE: (),
    FactKind.CONTACT_ZONE: (),
    FactKind.CONTACT_HEIGHT: (),
    FactKind.OUTGOING_SPEED: (),
    FactKind.SHOT_OUTCOME: (CONTACT, OUTCOME, *LINE_SOURCES),
    FactKind.SERVE_NUMBER: (OUTCOME,),
    FactKind.SERVE_RESULT: (OUTCOME,),
    FactKind.SERVE_REPLAY_INDEX: (OUTCOME,),
    FactKind.POINT_CORRESPONDENCE: (),
    FactKind.POINT_SERVER_TEAM: (SCORE,),
    FactKind.POINT_SERVER_PAIR: (IDENTITY, SCORE),
    FactKind.POINT_SERVER_PLAYER: (HITTER, IDENTITY),
    FactKind.POINT_WINNER: (SCORE,),
    FactKind.POINT_WINNER_PAIR: (IDENTITY, SCORE),
    FactKind.TERMINAL_CAUSE: (OUTCOME,),
    FactKind.SCORE_BEFORE: (SCORE,),
    FactKind.SCORE_AFTER: (SCORE,),
}
_POINT_SCORE_FIELDS = {
    FactKind.POINT_WINNER: "winner_team",
    FactKind.POINT_SERVER_TEAM: "server_team",
    FactKind.SCORE_BEFORE: "score_before",
    FactKind.SCORE_AFTER: "score_after",
}
_PAIR_SCORE_FIELDS = {
    FactKind.POINT_WINNER_PAIR: "winner_team",
    FactKind.POINT_SERVER_PAIR: "server_team",
}
_SERVE_FIELDS = {
    FactKind.SERVE_NUMBER: "serve_number",
    FactKind.SERVE_RESULT: "result",
    FactKind.SERVE_REPLAY_INDEX: "replay_index",
}
_IDENTITY_FIELDS = {
    FactKind.PLAYER_IDENTITY: ("local_player_id", "global_player_id"),
    FactKind.COURT_PAIR: ("court_side", "pair_key"),
    FactKind.SCORING_TEAM: ("court_side", "scoring_team"),
}
_PAIR_KINDS = frozenset(
    (FactKind.COURT_PAIR, FactKind.POINT_SERVER_PAIR, FactKind.POINT_WINNER_PAIR)
)
_IDENTITY_KINDS = _PAIR_KINDS | {FactKind.PLAYER_IDENTITY, FactKind.POINT_SERVER_PLAYER}
_CONFLICT_KINDS = frozenset(
    (
        FactKind.POINT_WINNER,
        FactKind.POINT_WINNER_PAIR,
        FactKind.SCORE_AFTER,
        FactKind.TERMINAL_CAUSE,
    )
)


def for_scored_splits(
    tables: Tables, splits: frozenset[str]
) -> dict[str, list[Record]]:
    clips = [row for row in tables["clips"] if row["split"] in splits]
    ids = {clip["id"] for clip in clips}
    return {
        name: clips
        if name == "clips"
        else [row for row in rows if "clip_id" not in row or row["clip_id"] in ids]
        for name, rows in tables.items()
    }


def _eligible_annotation(event: Record) -> bool:
    return event.get("adopted") is True and event["in_point"]


def _by_frame(events: Sequence[Record]) -> dict[int, Record]:
    counts = Counter(event["frame"] for event in events)
    return {event["frame"]: event for event in events if counts[event["frame"]] == 1}


def align_events(target: Tables, truth: Tables) -> dict[int, Record]:
    """Match the exact annotated event or a unique timestamp without consulting its class."""
    references: dict[str, list[Record]] = defaultdict(list)
    ref_clips = {row["id"]: row["clip_id"] for row in truth["clips"]}
    for event in truth["ball_events"]:
        if _eligible_annotation(event):
            references[ref_clips[event["clip_id"]]].append(event)
    predictions: dict[int, list[Record]] = defaultdict(list)
    for event in target["ball_events"]:
        predictions[event["clip_id"]].append(event)
    aligned = {}
    for clip in target["clips"]:
        annotations = references[clip["clip_id"]]
        by_source_id = {event["source_event_id"]: event for event in annotations}
        predicted = predictions[clip["id"]]
        for event in predicted:
            if event["event_source"] == "annotation":
                ref = by_source_id.get(event["source_event_id"])
                if ref is not None:
                    if event["frame"] != ref["frame"]:
                        raise ValueError(
                            f"annotated event timeline disagrees in {clip['clip_id']}"
                        )
                    aligned[event["id"]] = ref
        frames = _by_frame(
            [
                event
                for event in predicted
                if event["event_source"] != "annotation" and event["in_point"]
            ]
        )
        certain = _by_frame(
            [event for event in annotations if event["status"] == "certain"]
        )
        pairs = match_event_pairs(
            np.array(list(frames), dtype=np.int64),
            np.array(list(certain), dtype=np.int64),
            CONTACT_TOLERANCE_FRAMES,
        )
        for observed, ref_frame in pairs:
            aligned[frames[int(observed)]["id"]] = certain[int(ref_frame)]
    return aligned


def _line_witnesses(
    tables: Tables, policy: OutcomeGtPolicy
) -> dict[int, list[Witness]]:
    references, _ = line_call_references(
        {**tables, "shot_attributions": derive_shot_attributions(tables)},
        policy,
    )
    rows: dict[int, list[Witness]] = defaultdict(list)
    for item in references:
        for view in item.contact.views:
            rows[view.id].append(
                Witness(
                    item.label,
                    item.source,
                    {
                        "reference_event_id": view.id,
                        "source_event_id": view.event["source_event_id"],
                        "frame": view.event["frame"],
                        "detail": item.detail,
                        **(
                            {"gt_sha256": policy.gt_sha256}
                            if item.source != "returned_in"
                            else {}
                        ),
                    },
                )
            )
    return rows


def _interval_witnesses(
    rows: Sequence[Record],
    field: str,
    start: int,
    stop: int,
    source: str,
) -> list[Witness]:
    result = []
    for row in rows:
        lo = max(start, row["start_frame"])
        hi = min(stop, row["end_frame"])
        if lo < hi and row[field] is not None:
            result.append(
                Witness(
                    row[field],
                    source,
                    {
                        "row_id": row.get("id"),
                        "start_frame": lo,
                        "stop_frame_exclusive": hi,
                        "identity_links_sha256": row["evidence_json"].get(
                            "links_sha256"
                        ),
                    },
                )
            )
    return sorted(
        result,
        key=lambda item: (
            item.evidence["start_frame"],
            item.evidence["stop_frame_exclusive"],
            item.value,
        ),
    )


class References:
    def __init__(
        self,
        target: Tables,
        truth: Tables,
        visual: Mapping[tuple[str, str], VisualLabel],
        hitter_sha256: str,
        policy: OutcomeGtPolicy,
        *,
        annotation: Tables | None = None,
    ) -> None:
        self.policy = policy
        self.hitter_sha256 = hitter_sha256
        self.visual = visual
        self.reference_clip = {clip["clip_id"]: clip["id"] for clip in truth["clips"]}
        self.ref_events = align_events(target, truth)
        self.ref_matches = {
            clip["id"]: clip.get("match_context_id") for clip in truth["clips"]
        }
        self.sequence_team_order = {
            row["match_context_id"]
            for row in target.get("match_sequence_runs", ())
            if row["settings"].get("opening") == FIRST_SERVER_A
        }
        self.labels = {row["clip_id"]: row for row in truth["point_outcome_gt_labels"]}
        self.points = point_references(target, truth, self.labels)
        [target_ingest] = target["ingest_runs"]
        self.target_projects_sha256 = target_ingest.get("projects_json_sha256")
        self.projects_sha256 = truth["point_outcome_gt_releases"][0][
            "projects_json_sha256"
        ]
        self.lines = _line_witnesses(truth, policy)
        self.serve_attempts: dict[int, list[Record]] = defaultdict(list)
        for row in truth["point_outcome_gt_serve_attempts"]:
            if row["ball_event_id"] is not None:
                self.serve_attempts[row["ball_event_id"]].append(row)
        self.gt_labels = {row["id"]: row for row in target["point_outcome_gt_labels"]}
        self.gt_attempts = {
            row["id"]: row for row in target["point_outcome_gt_serve_attempts"]
        }
        self.gt_releases: dict[int, Record] = {
            row["id"]: row for row in target["point_outcome_gt_releases"]
        }
        self.target_attempts = {
            row["id"]: row for row in target.get("serve_attempts", ())
        }
        self.target_events = {row["id"]: row for row in target["ball_events"]}
        self.shared_scoring_contacts = {
            ref["id"]
            for event_id, ref in self.ref_events.items()
            if self.target_events[event_id]["event_source"] == "annotation"
            and self.target_events[event_id].get("court_side") == ref.get("court_side")
        }
        self.target_pairs = {row["id"]: row for row in target["team_pair_assignments"]}
        annotation = truth if annotation is None else annotation
        self.identities: dict[tuple[int, int], list[Record]] = defaultdict(list)
        for row in annotation["player_identity_maps"]:
            if row["evidence_json"].get("source") == "annotation":
                self.identities[row["clip_id"], row["local_player_id"]].append(row)
        self.pairs: dict[tuple[int, int], list[Record]] = defaultdict(list)
        for row in annotation["team_pair_assignments"]:
            if row["evidence_json"].get("source") != "annotation":
                continue
            if row["court_side"] is not None:
                self.pairs[row["clip_id"], row["court_side"]].append(row)
        self.teams = split_team_references(truth, self.pairs)

    def _teams_for(self, record: FactRecord, ref_clip: int) -> SplitTeams | None:
        match = self.ref_matches.get(ref_clip)
        return (
            self.teams.get((match, record.subject.split)) if match is not None else None
        )

    def _scoring_team(
        self,
        record: FactRecord,
        clip: int,
        rows: Sequence[Record],
        start: int,
        stop: int,
    ) -> list[Witness]:
        teams = self._teams_for(record, clip)
        if teams is None:
            return []
        sequence_source = (
            record.prediction is not None
            and record.prediction.source.kind == SourceKind.MATCH_SEQUENCE
        )
        if sequence_source and (
            record.subject.match_context_id not in self.sequence_team_order
            or teams.first_server not in ("A", "B")
        ):
            return []
        by_pair = {
            pair: sequence_reference_side(team, teams.first_server)
            if sequence_source and teams.first_server is not None
            else team
            for team, pair in teams.pair_by_team.items()
        }
        return [
            Witness(
                by_pair[item.value],
                SCORE,
                {
                    **item.evidence,
                    "scoring_anchors": teams.anchors,
                    "ledger_first_server": teams.first_server,
                },
            )
            for item in _interval_witnesses(rows, "pair_key", start, stop, IDENTITY)
            if item.value in by_pair
        ]

    def _identity(self, record: FactRecord, clip: int) -> list[Witness]:
        subject, kind = record.subject, record.kind
        if subject.frame is None or subject.end_frame is None:
            return []
        selector, field = _IDENTITY_FIELDS[kind]
        if selector == "local_player_id":
            assert subject.local_player_id is not None
            rows = self.identities.get((clip, subject.local_player_id), ())
        else:
            side = (record.metadata or {}).get(selector)
            rows = self.pairs.get((clip, side), ()) if side is not None else ()
        if kind == FactKind.SCORING_TEAM:
            return self._scoring_team(record, clip, rows, subject.frame, subject.end_frame)
        return _interval_witnesses(
            rows,
            field,
            subject.frame,
            subject.end_frame,
            IDENTITY,
        )

    def _hitter(self, record: FactRecord, event: Record) -> Witness | None:
        label = self.visual.get((record.subject.clip_id, event["source_event_id"]))
        if label is None or label.gt_local_player_id is None:
            return None
        if (label.frame, label.subtype) != (event["frame"], event["subtype"]):
            raise ValueError(f"Visual hitter reference disagrees with the annotated contacts: {label.key}")
        return Witness(
            label.gt_local_player_id,
            HITTER,
            {
                "sha256": self.hitter_sha256,
                "source_event_id": label.source_event_id,
                "frame": label.frame,
                "visibility_status": label.visibility_status,
            },
        )

    def _score(self, record: FactRecord, point: PointReference) -> list[Witness]:
        score = point.score
        if score is None:
            return []
        kind = record.kind
        field = _POINT_SCORE_FIELDS.get(kind) or _PAIR_SCORE_FIELDS[kind]
        value = score.get(field)
        evidence = {
            "table": score["table"],
            "row_id": score["row_id"],
            "field": field,
            "projects_sha256": self.projects_sha256,
        }
        if kind in _PAIR_SCORE_FIELDS:
            evidence["scoring_team"] = value
            teams = self._teams_for(record, self.reference_clip[record.subject.clip_id])
            value = teams.pair_by_team.get(value) if teams else None
        elif point.first_server is not None and value is not None:
            evidence["ledger_first_server"] = point.first_server
            if field.startswith("score_"):
                value = sequence_reference_count(
                    count_from_dict(value), point.first_server
                )
            else:
                value = sequence_reference_side(value, point.first_server)
        return [Witness(value, SCORE, evidence)] if value is not None else []

    def _terminal(self, label: Record) -> tuple[list[Witness], str | None]:
        cause = label["terminal_cause"]
        held = self.policy.hold(label)
        if label["winner_consistency"] == "conflict":
            held = held or "outcome_gt_winner_conflict"
        if cause in ("unknown", "other") or label["undetermined_reason"]:
            held = held or "gt_terminal_cause_unresolved"
        return [
            Witness(
                cause,
                OUTCOME,
                {
                    "table": "point_outcome_gt_labels",
                    "row_id": label["id"],
                    "gt_sha256": self.policy.gt_sha256,
                    "label_source_kind": label["label_source_kind"],
                    "confidence": label["confidence"],
                    "undetermined_reason": label["undetermined_reason"],
                },
            )
        ], held

    def _serves(
        self, kind: FactKind, event: Record
    ) -> tuple[list[Witness], str | None]:
        field = _SERVE_FIELDS[kind]
        known, unresolved = [], []
        for row in self.serve_attempts.get(event["id"], ()):
            evidence = row.get("result_evidence_json", {})
            witness = Witness(
                row[field],
                OUTCOME,
                {
                    "table": "point_outcome_gt_serve_attempts",
                    "row_id": row["id"],
                    "gt_sha256": self.policy.gt_sha256,
                    "result_basis": row["result_basis"],
                    "reference_event_id": event["id"],
                    "evidence_ball_event_ids": evidence.get("ball_event_ids", []),
                    "result_evidence_reason": evidence.get("reason"),
                    "frame": event["frame"],
                },
            )
            if row[field] in (None, "unknown") or (
                field == "result" and row["result_basis"] == ServeEvidenceBasis.UNKNOWN
            ):
                unresolved.append(witness)
            else:
                known.append(witness)
        if known:
            return known, None
        return unresolved, f"gt_{field}_unresolved" if unresolved else None

    def _witnesses(self, record: FactRecord, clip: int) -> list[Witness]:
        kind, subject = record.kind, record.subject
        if kind in _IDENTITY_FIELDS:
            return self._identity(record, clip)
        event = (
            self.ref_events.get(subject.event_id)
            if subject.event_id is not None
            else None
        )
        if event is None:
            return []
        contact_field = {
            FactKind.CONTACT_KIND: "kind",
            FactKind.CONTACT_SUBTYPE: "subtype",
            FactKind.CONTACT_COURT_SIDE: "court_side",
        }.get(kind)
        if contact_field is not None:
            value = event.get(contact_field)
            if kind == FactKind.CONTACT_COURT_SIDE and value not in (-1, 1):
                return []
            return (
                [
                    Witness(
                        value,
                        CONTACT,
                        {
                            "source_event_id": event["source_event_id"],
                            "frame": event["frame"],
                            "row_id": event["id"],
                            "status": event["status"],
                        },
                    )
                ]
                if value is not None
                else []
            )
        if event["kind"] != "shot":
            return []
        if kind == FactKind.SHOT_HITTER:
            hitter = self._hitter(record, event)
            return [hitter] if hitter is not None else []
        if kind == FactKind.POINT_SERVER_PLAYER:
            hitter = self._hitter(record, event)
            if hitter is None:
                return []
            items = _interval_witnesses(
                self.identities.get((clip, hitter.value), ()),
                "global_player_id",
                event["frame"],
                event["frame"] + 1,
                IDENTITY,
            )
            return [
                Witness(
                    item.value,
                    IDENTITY,
                    {**item.evidence, "visual_hitter": hitter.evidence},
                )
                for item in items
            ]
        if kind == FactKind.LANDING_RESULT:
            return self.lines.get(event["id"], [])
        return []

    def _gt_release(self, source: FactSource) -> Record:
        label_id = source.row_id
        if source.table == "point_outcome_gt_serve_attempts":
            label_id = self.gt_attempts.get(label_id, {}).get("label_id")
        elif source.table != "point_outcome_gt_labels":
            return {}
        label = self.gt_labels.get(label_id, {})
        return self.gt_releases.get(label.get("release_id"), {})

    def _annotated_serve_relation(
        self,
        source: FactSource,
        witnesses: Sequence[Witness],
    ) -> ReferenceStatus:
        if source.table != "serve_attempts":
            return ReferenceStatus.UNRESOLVED
        row = self.target_attempts.get(source.row_id, {})
        evidence = row.get("evidence_json", {})
        # A prediction can cite one of the saved, conflicting observations.
        path = source.field.split("/")
        serve_id = row.get("ball_event_id")
        if len(path) == 4 and path[:2] == ["evidence_json", "overlapping_observations"]:
            observations = evidence.get("overlapping_observations", ())
            if not path[2].isdecimal() or int(path[2]) >= len(observations):
                return ReferenceStatus.UNRESOLVED
            evidence = observations[int(path[2])]
            serve_id = evidence.get("ball_event_id")
        reason = evidence.get("result_reason")
        if reason not in ("certain_in_point_return", "net_fault", "service_let"):
            return ReferenceStatus.UNRESOLVED
        if all(
            item.evidence.get("result_basis")
            in (ServeEvidenceBasis.ACE, ServeEvidenceBasis.VISUAL, ServeEvidenceBasis.REVIEWED)
            for item in witnesses
        ):
            return ReferenceStatus.INDEPENDENT
        if reason != "certain_in_point_return":
            return ReferenceStatus.UNRESOLVED
        event_ids = set(evidence.get("evidence_ball_event_ids") or ()) | {serve_id}
        mapped = {
            self.ref_events[key]["id"]
            for key in event_ids
            if key in self.ref_events
            and self.target_events[key]["event_source"] == "annotation"
        }
        for item in witnesses:
            ref_evidence = set(item.evidence.get("evidence_ball_event_ids") or ())
            required = ref_evidence | {item.evidence.get("reference_event_id")}
            if (
                item.evidence.get("result_basis") != ServeEvidenceBasis.RETURNED
                or not ref_evidence
                or not required <= mapped
            ):
                return ReferenceStatus.UNRESOLVED
        return ReferenceStatus.SAME_SOURCE

    def _relation(
        self, record: FactRecord, witnesses: Sequence[Witness]
    ) -> ReferenceStatus:
        source = (
            record.prediction.source if record.prediction is not None else record.source
        )
        if record.kind == FactKind.SCORING_TEAM and source.kind == SourceKind.MATCH_SEQUENCE:
            # Annotated sequence inputs include the same annotated service-court
            # observations used by these witnesses to name the pairs.
            if any(
                anchor["reference_event_id"] in self.shared_scoring_contacts
                for item in witnesses for anchor in item.evidence["scoring_anchors"]
            ):
                return ReferenceStatus.SAME_SOURCE
            return ReferenceStatus.UNRESOLVED
        if source.kind == SourceKind.PROJECTS_JSON or (
            source.kind == SourceKind.OUTCOME_GT
            and record.kind == FactKind.POINT_WINNER
        ):
            pin = (
                self._gt_release(source).get("projects_json_sha256")
                if source.kind == SourceKind.OUTCOME_GT
                or source.table == "point_outcome_gt_labels"
                else self.target_projects_sha256
            )
            if pin and all(
                item.evidence.get("projects_sha256") == pin for item in witnesses
            ):
                return ReferenceStatus.SAME_SOURCE
            return ReferenceStatus.UNRESOLVED
        if source.kind == SourceKind.OUTCOME_GT:
            pin = self._gt_release(source).get("gt_sha256")
            if pin and all(item.evidence.get("gt_sha256") == pin for item in witnesses):
                return ReferenceStatus.SAME_SOURCE
            return ReferenceStatus.UNRESOLVED
        if (
            source.kind == SourceKind.DERIVED_ANNOTATION_SCORE
            and record.kind == FactKind.SERVE_RESULT
        ):
            return self._annotated_serve_relation(source, witnesses)
        if source.kind in (SourceKind.UNKNOWN, SourceKind.MANUAL_CONFIRMED) and (
            record.value is not None or record.prediction is not None
        ):
            return ReferenceStatus.UNRESOLVED
        if source.kind == SourceKind.ANNOTATION and all(
            item.source == CONTACT for item in witnesses
        ):
            return ReferenceStatus.SAME_SOURCE
        if source.kind == SourceKind.ANNOTATION_IDENTITY and all(
            item.source == IDENTITY for item in witnesses
        ):
            return ReferenceStatus.SAME_SOURCE
        if source.kind == SourceKind.COURT_PAIR:
            row = self.target_pairs[source.row_id]
            if row["evidence_json"].get("source") == "annotation" and all(
                item.source in (SCORE, IDENTITY) for item in witnesses
            ):
                return ReferenceStatus.SAME_SOURCE
        return ReferenceStatus.INDEPENDENT

    def _reviewed_opening(self, record: FactRecord) -> Reference:
        binding = (record.metadata or {})["reviewed_opening"]
        label = self.gt_labels[binding["label_id"]]
        anchor = self.target_events[binding["opening_event_id"]]
        assignment = self.target_pairs[binding["opening_assignment_id"]]
        score = label["evidence_json"][SEQUENCE_BINDING]["score"]
        server = score["server_team"]
        team = server if anchor["court_side"] == assignment["court_side"] else other_side(server)
        return Reference(
            ReferenceStatus.SAME_SOURCE,
            (Witness(team, SCORE, {
                "label_id": label["id"], "opening_event_id": anchor["id"],
                "opening_assignment_id": assignment["id"],
            }),),
        )

    def _shot_outcome(self, record: FactRecord) -> Reference:
        metadata = record.metadata or {}
        if record.source.kind == SourceKind.CONTINUED_PLAY:
            event_ids = [record.subject.event_id, *metadata["evidence_event_ids"]]
            reference = [
                self.ref_events[event_id] for event_id in event_ids
                if event_id in self.ref_events and self.target_events[event_id]["event_source"] == "annotation"
            ]
            if len(reference) == len(event_ids):
                return Reference(
                    ReferenceStatus.SAME_SOURCE,
                    (Witness("legal", CONTACT, {"event_ids": [row["id"] for row in reference]}),),
                )
        if record.source.kind == SourceKind.OUTCOME_GT:
            return choose_reference(
                record.kind,
                [
                    Witness("legal" if cause == "unreturned" else cause, OUTCOME, witness.evidence)
                    for key in metadata["outcome_gt_label_ids"]
                    for evidence, hold in (self._terminal(self.gt_labels[key]),)
                    if hold is None
                    for witness in evidence
                    for cause in (witness.value,)
                ],
                same_source=True,
            )
        return choose_reference(record.kind, [], same_source=False)

    def for_record(self, record: FactRecord) -> Reference:
        kind, subject = record.kind, record.subject
        if record.source.kind == SourceKind.REVIEWED_OPENING_SERVE:
            return self._reviewed_opening(record)
        if kind == FactKind.SHOT_OUTCOME:
            return self._shot_outcome(record)
        clip = self.reference_clip[subject.clip_id]
        point = self.points.get(subject.clip_db_id)
        unresolved = None
        if (
            kind in _POINT_SCORE_FIELDS
            or kind in _PAIR_SCORE_FIELDS
            or kind == FactKind.TERMINAL_CAUSE
        ):
            if point is None or (
                kind == FactKind.TERMINAL_CAUSE and point.label is None
            ):
                return choose_reference(kind, [], same_source=False)
            if point.hold_reason or subject.point_id != point.point_id:
                return choose_reference(
                    kind,
                    [],
                    same_source=False,
                    unresolved=point.hold_reason or "reference_point_mismatch",
                )
            if kind == FactKind.TERMINAL_CAUSE:
                assert point.label is not None
                witnesses, unresolved = self._terminal(point.label)
            elif point.score_hold_reason:
                witnesses, unresolved = [], point.score_hold_reason
            else:
                witnesses = self._score(record, point)
                if (
                    kind in _CONFLICT_KINDS
                    and point.label is not None
                    and point.label["evidence_json"].get(REVIEW_CONFLICT) is not None
                ):
                    unresolved = REVIEW_CONFLICT
                elif not witnesses:
                    unresolved = "reference_point_score_unresolved"
        elif kind in _SERVE_FIELDS:
            event = (
                self.ref_events.get(subject.event_id)
                if subject.event_id is not None
                else None
            )
            witnesses, unresolved = (
                self._serves(kind, event)
                if event is not None and event["kind"] == "shot"
                else ([], None)
            )
        else:
            witnesses = self._witnesses(record, clip) if REFERENCE_BY_KIND[kind] else []

        relation = (
            self._relation(record, witnesses) if witnesses and not unresolved else None
        )
        return choose_reference(
            kind,
            witnesses,
            same_source=relation == ReferenceStatus.SAME_SOURCE,
            interval=kind in _IDENTITY_FIELDS,
            unresolved=unresolved
            or (
                "reference_provenance_unverified"
                if relation == ReferenceStatus.UNRESOLVED
                else None
            ),
        )

    def for_ledger(
        self,
        ledger: FactLedger,
        scored_splits: frozenset[str],
    ) -> tuple[dict[str, Reference], dict[str, str]]:
        refs = {
            row.id: self.for_record(row)
            for row in ledger.records
            if row.subject.split in scored_splits
            and row.decision != Decision.NOT_APPLICABLE
        }
        overlap: Counter[tuple[str, str]] = Counter()
        for row in ledger.records:
            if (
                row.subject.split == "train"
                and row.kind == FactKind.PLAYER_IDENTITY
                and row.source.kind == SourceKind.AUTO_LINK
                and row.value is not None
            ):
                for witness in refs[row.id].witnesses:
                    frames = (
                        witness.evidence["stop_frame_exclusive"]
                        - witness.evidence["start_frame"]
                    )
                    overlap[row.value, witness.value] += frames
        return refs, training_identity_assignment(overlap)


def comparison_identity_value(
    record: FactRecord, value: object, mapping: Mapping[str, str]
) -> object:
    if not isinstance(value, str) or record.kind not in _IDENTITY_KINDS:
        return value
    if record.source.kind == SourceKind.ANNOTATION_IDENTITY:
        return value
    if record.kind not in _PAIR_KINDS or not value.startswith("["):
        return mapping.get(value)
    try:
        players = json.loads(value)
    except json.JSONDecodeError:
        return None
    if not isinstance(players, list) or len(players) < 2:
        return None
    if any(not isinstance(player, str) or player not in mapping for player in players):
        return None
    return pair_key(tuple(sorted(mapping[player] for player in players)))
