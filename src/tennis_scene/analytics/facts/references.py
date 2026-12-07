"""Match audit facts to their named references in one pinned timeline."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from src.tennis_scene.analytics.comparison.components import (
    training_identity_assignment,
)
from src.tennis_scene.analytics.comparison.inputs import CONTACT_TOLERANCE_FRAMES
from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.audit import Reference, Witness, choose_reference
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
    SourceKind,
)
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.outcome_gt.line_calls import line_call_references
from src.tennis_scene.analytics.sequence_outcomes import (
    REVIEW_CONFLICT,
    SEQUENCE_BINDING,
)
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.analytics.visual_labels import VisualLabel
from src.utils.physics.ball.events import match_event_pairs

CONTACT = "v4_contact"
HITTER = "visual_hitter"
IDENTITY = "annotation_identity"
SCORE = "projects_json"
OUTCOME = "outcome_gt_v2"
LINE_SOURCES = ("gt_terminal_out", "gt_terminal_in", "returned_in", "gt_serve")
REFERENCE_BY_KIND: dict[FactKind, tuple[str, ...]] = {
    FactKind.CONTACT_KIND: (CONTACT,),
    FactKind.CONTACT_SUBTYPE: (CONTACT,),
    FactKind.SHOT_HITTER: (HITTER,),
    FactKind.PLAYER_IDENTITY: (IDENTITY,),
    FactKind.COURT_PAIR: (IDENTITY,),
    FactKind.SCORING_TEAM: (IDENTITY, SCORE),
    FactKind.LANDING_RESULT: LINE_SOURCES,
    FactKind.LANDING_LANE: (),
    FactKind.LANDING_DEPTH: (),
    FactKind.LANDING_COURSE: (),
    FactKind.CONTACT_ZONE: (),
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
_IDENTITY_KINDS = frozenset(
    (
        FactKind.PLAYER_IDENTITY,
        FactKind.COURT_PAIR,
        FactKind.POINT_SERVER_PLAYER,
        FactKind.POINT_SERVER_PAIR,
        FactKind.POINT_WINNER_PAIR,
    )
)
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
    return event.get("adopted_in_v4") is True and event["in_point"]


def _by_frame(events: Sequence[Record]) -> dict[int, Record]:
    counts = Counter(event["frame"] for event in events)
    return {event["frame"]: event for event in events if counts[event["frame"]] == 1}


def align_events(target: Tables, truth: Tables) -> dict[int, Record]:
    """Match the exact V4 event or a unique timestamp without consulting its class."""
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
                            f"V4 event timeline disagrees in {clip['clip_id']}"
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


def _score_points(tables: Tables, labels: Mapping[int, Record]) -> dict[int, Record]:
    score_rows: dict[int, list[Record]] = defaultdict(list)
    for point in tables["points"]:
        if (
            point["score_status"] == "confirmed"
            and point["score_source"] == "projects_json"
        ):
            score_rows[point["clip_id"]].append(
                {
                    "table": "points",
                    "row_id": point["id"],
                    "winner_team": point["winner_team"],
                    "server_team": point["server_team"],
                    "score_before": point["score_before_json"],
                    "score_after": point["score_after_json"],
                }
            )
    for clip, label in labels.items():
        binding = label["evidence_json"].get(SEQUENCE_BINDING, {})
        if (score := binding.get("score")) is not None and not binding.get(
            "hold_reason"
        ):
            score_rows[clip].append(
                {
                    "table": "point_outcome_gt_labels",
                    "row_id": label["id"],
                    **score,
                }
            )
    return {clip: rows[0] for clip, rows in score_rows.items() if len(rows) == 1}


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
        self.labels = {row["clip_id"]: row for row in truth["point_outcome_gt_labels"]}
        self.points = _score_points(truth, self.labels)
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
        self.gt_releases = {
            row["id"]: row["gt_sha256"] for row in target["point_outcome_gt_releases"]
        }
        self.target_pairs = {row["id"]: row for row in target["team_pair_assignments"]}
        annotation = truth if annotation is None else annotation
        self.identities: dict[tuple[int, int], list[Record]] = defaultdict(list)
        for row in annotation["player_identity_maps"]:
            if row["evidence_json"].get("source") == "annotation":
                self.identities[row["clip_id"], row["local_player_id"]].append(row)
        self.pairs: dict[tuple[int, int], list[Record]] = defaultdict(list)
        roster: dict[str, set[str]] = defaultdict(set)
        for row in annotation["team_pair_assignments"]:
            if row["evidence_json"].get("source") != "annotation":
                continue
            if row["court_side"] is not None:
                self.pairs[row["clip_id"], row["court_side"]].append(row)
            if row["scoring_team"] is not None and row["pair_key"] is not None:
                roster[row["scoring_team"]].add(row["pair_key"])
        self.roster = {
            team: next(iter(pairs)) for team, pairs in roster.items() if len(pairs) == 1
        }
        # A score comparison requires a unique point in its clip.
        self.target_point_counts = Counter(row["clip_id"] for row in target["points"])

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
        return _interval_witnesses(
            rows,
            field,
            subject.frame,
            subject.end_frame,
            SCORE if kind == FactKind.SCORING_TEAM else IDENTITY,
        )

    def _hitter(self, record: FactRecord, event: Record) -> Witness | None:
        label = self.visual.get((record.subject.clip_id, event["source_event_id"]))
        if label is None or label.gt_local_player_id is None:
            return None
        if (label.frame, label.subtype) != (event["frame"], event["subtype"]):
            raise ValueError(f"Visual hitter reference disagrees with V4: {label.key}")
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

    def _score(self, record: FactRecord, clip: int) -> list[Witness]:
        if (
            self.target_point_counts[record.subject.clip_db_id] != 1
            or clip not in self.points
        ):
            return []
        kind = record.kind
        point = self.points[clip]
        field = _POINT_SCORE_FIELDS.get(kind) or _PAIR_SCORE_FIELDS[kind]
        value = point.get(field)
        evidence = {
            "table": point["table"],
            "row_id": point["row_id"],
            "field": field,
            "projects_sha256": self.projects_sha256,
        }
        if kind in _PAIR_SCORE_FIELDS:
            value = self.roster.get(value)
            evidence["scoring_team"] = point.get(field)
        return [Witness(value, SCORE, evidence)] if value is not None else []

    def _witnesses(self, record: FactRecord, clip: int) -> list[Witness]:
        kind, subject = record.kind, record.subject
        if kind in _IDENTITY_FIELDS:
            return self._identity(record, clip)
        if kind in _POINT_SCORE_FIELDS or kind in _PAIR_SCORE_FIELDS:
            return self._score(record, clip)
        label = self.labels.get(clip)
        if kind == FactKind.TERMINAL_CAUSE:
            if label is None or self.policy.hold(label) is not None:
                return []
            cause = label["terminal_cause"]
            if cause in ("unknown", "other") or label["undetermined_reason"]:
                return []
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
                    },
                )
            ]
        event = (
            self.ref_events.get(subject.event_id)
            if subject.event_id is not None
            else None
        )
        if event is None:
            return []
        if kind in (FactKind.CONTACT_KIND, FactKind.CONTACT_SUBTYPE):
            value = event["kind" if kind == FactKind.CONTACT_KIND else "subtype"]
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
        if kind in _SERVE_FIELDS:
            field = _SERVE_FIELDS[kind]
            return [
                Witness(
                    row[field],
                    OUTCOME,
                    {
                        "table": "point_outcome_gt_serve_attempts",
                        "row_id": row["id"],
                        "gt_sha256": self.policy.gt_sha256,
                        "result_basis": row["result_basis"],
                        "reference_event_id": event["id"],
                        "frame": event["frame"],
                    },
                )
                for row in self.serve_attempts.get(event["id"], ())
                if row[field] not in (None, "unknown")
                and (field != "result" or row["result_basis"] != "unknown")
            ]
        return []

    def _same_source(self, record: FactRecord, witnesses: Sequence[Witness]) -> bool:
        source = (
            record.prediction.source if record.prediction is not None else record.source
        )
        if source.kind == SourceKind.PROJECTS_JSON:
            return all(item.source == SCORE for item in witnesses)
        if source.kind == SourceKind.ANNOTATION:
            return all(item.source == CONTACT for item in witnesses)
        if source.kind == SourceKind.ANNOTATION_IDENTITY:
            return all(item.source == IDENTITY for item in witnesses)
        if source.kind == SourceKind.COURT_PAIR:
            row = self.target_pairs[source.row_id]
            return row["evidence_json"].get("source") == "annotation" and all(
                item.source in (SCORE, IDENTITY) for item in witnesses
            )
        if source.kind == SourceKind.OUTCOME_GT:
            label_id = (
                source.row_id
                if source.table == "point_outcome_gt_labels"
                else (self.gt_attempts.get(source.row_id, {}).get("label_id"))
            )
            release_id = self.gt_labels.get(label_id, {}).get("release_id")
            gt_sha = self.gt_releases.get(release_id)
            return gt_sha is not None and all(
                item.evidence.get("gt_sha256") == gt_sha for item in witnesses
            )
        return False

    def for_record(self, record: FactRecord) -> Reference:
        kind = record.kind
        clip = self.reference_clip[record.subject.clip_id]
        label = self.labels.get(clip, {})
        conflict = label.get("evidence_json", {}).get(REVIEW_CONFLICT)
        related_conflict = conflict is not None and kind in _CONFLICT_KINDS
        witnesses = self._witnesses(record, clip) if REFERENCE_BY_KIND[kind] else []
        return choose_reference(
            kind,
            witnesses,
            same_source=self._same_source(record, witnesses) if witnesses else False,
            interval=kind in _IDENTITY_FIELDS,
            unresolved=REVIEW_CONFLICT if related_conflict else None,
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
    return "+".join(sorted(mapping.get(player, player) for player in value.split("+")))
