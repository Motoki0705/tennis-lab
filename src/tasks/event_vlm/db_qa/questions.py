"""Compose video questions from the facts admitted by the ledger reading."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from src.tennis_scene.analytics.events import interval_in_coverage
from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
)
from src.tennis_scene.analytics.facts.readings import (
    AdoptedFact,
    AdoptionBasis,
    FactReading,
    ReadingMode,
)
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

from .schema import AnswerSpec, DbQaQuestionType, SplitName
from .video_design import VIDEO_DESIGN_BY_QUESTION_TYPE

if TYPE_CHECKING:
    from src.tennis_scene.analytics.export import Record
    from src.tennis_scene.analytics.facts.context import Tables

SERVE_SUBTYPES = frozenset({"serve_overhead", "serve_underhand"})
FIXED_BOUNCE_WINDOW_BEFORE_S = 0.25
FIXED_BOUNCE_WINDOW_AFTER_S = 0.75
FIXED_BOUNCE_BOUNDARY_MARGIN_S = 0.125
NET_SPLIT_EQUAL_MARGIN_S = 0.125
DURATION_TOLERANCE_S = 0.125
LINE_ANSWERS = ("in", "out_long", "out_wide", "out_both")
TERMINAL_ANSWERS = (
    "net_error",
    "out_long",
    "out_wide",
    "out_both",
    "unreturned",
    "double_fault",
    "other",
)
_GT_LABELS = "point_outcome_gt_labels"
_GT_ATTEMPTS = "point_outcome_gt_serve_attempts"
_GEOMETRY_QUESTIONS: tuple[DbQaQuestionType, ...] = (
    "shot_course",
    "landing_line_call",
    "shot_to_bounce_duration",
    "net_split_time_comparison",
    "bounce_within_fixed_window",
)
_SHOT_QUESTIONS: tuple[DbQaQuestionType, ...] = (
    "net_zone_player_count",
    *_GEOMETRY_QUESTIONS,
)
_CONTACT_LABELS_PROMPT = ". ".join(
    f"{kind} allows " + ", ".join(EVENT_SUBTYPES_V4[i] for i in indices)
    for kind, indices in zip(EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True)
)


class QuestionKey(NamedTuple):
    split: str
    clip_id: str
    question_type: DbQaQuestionType
    match_point_key: str
    anchor_events: tuple[str, ...]


@dataclass(frozen=True)
class Draft:
    key: QuestionKey
    clip_db_id: int
    target_frames: tuple[int, ...]
    start: int
    stop: int
    dense: tuple[tuple[int, int], ...]
    body: str
    answer: AnswerSpec
    facts: tuple[AdoptedFact, ...]


@dataclass(frozen=True)
class Exclusion:
    key: QuestionKey
    reason: str
    facts: tuple[FactRecord, ...]


@dataclass
class QuestionPlan:
    questions: list[Draft] = field(default_factory=list)
    exclusions: list[Exclusion] = field(default_factory=list)


@dataclass(frozen=True)
class Selection:
    fact: AdoptedFact | None
    records: tuple[FactRecord, ...]
    reason: str | None = None


class FactIndex:
    def __init__(
        self,
        ledger: FactLedger,
        reading: FactReading,
        tables: Tables,
        gt_release_id: int | None,
    ) -> None:
        self.adopted = {fact.original.id: fact for fact in reading.records}
        label_ids = {
            row["id"]
            for row in tables.get(_GT_LABELS, ())
            if row["release_id"] == gt_release_id
        }
        attempt_ids = {
            row["id"]
            for row in tables.get(_GT_ATTEMPTS, ())
            if row["label_id"] in label_ids
        }
        by_event: dict[tuple[int, FactKind], list[FactRecord]] = defaultdict(list)
        by_point: dict[tuple[int, FactKind], list[FactRecord]] = defaultdict(list)
        self.keys_by_point: dict[int, set[str]] = defaultdict(set)
        for record in ledger.records:
            source = record.source
            if (source.table == _GT_LABELS and source.row_id not in label_ids) or (
                source.table == _GT_ATTEMPTS and source.row_id not in attempt_ids
            ):
                continue
            subject = record.subject
            if subject.event_id is not None:
                by_event[subject.event_id, record.kind].append(record)
            if subject.point_id is not None:
                by_point[subject.point_id, record.kind].append(record)
                if subject.match_point_key is not None:
                    self.keys_by_point[subject.point_id].add(subject.match_point_key)
        self.by_event = by_event
        self.by_point = by_point
        self.identities: dict[tuple[int, int], list[FactRecord]] = defaultdict(list)
        for record in ledger.records:
            local = record.subject.local_player_id
            if record.kind == FactKind.PLAYER_IDENTITY and local is not None:
                self.identities[record.subject.clip_db_id, local].append(record)

    def choose(self, records: Iterable[FactRecord]) -> Selection:
        candidates = tuple(sorted(records, key=lambda row: row.id))
        available = [
            self.adopted[row.id] for row in candidates if row.id in self.adopted
        ]
        if not available:
            return Selection(
                None, candidates, "fact_unavailable" if candidates else "fact_missing"
            )
        confirmed = [
            fact
            for fact in available
            if fact.admission.adoption_basis == AdoptionBasis.CONFIRMED
        ]
        available = confirmed or available
        if any(fact.value != available[0].value for fact in available):
            return Selection(
                None,
                tuple(fact.original for fact in available),
                "conflicting_adopted_facts",
            )
        # Prefer the admitted operational row when the same answer is also stored in a GT binding.
        chosen = min(
            available,
            key=lambda fact: (
                fact.original.source.table in (_GT_LABELS, _GT_ATTEMPTS),
                fact.original.id,
            ),
        )
        return Selection(chosen, candidates)

    def event(self, event: int, kind: FactKind) -> Selection:
        return self.choose(self.by_event[event, kind])

    def point(self, point: int, kind: FactKind) -> Selection:
        return self.choose(self.by_point[point, kind])


def _enum(value: str, allowed: tuple[str, ...]) -> AnswerSpec:
    return AnswerSpec(
        answer_type="enum", value=value, answer_bucket=value, allowed_values=allowed
    )


def _duration(seconds: float) -> AnswerSpec:
    thresholds = ((0.5, "lt_0.5s"), (1, "0.5_to_1.0s"), (1.5, "1.0_to_1.5s"))
    return AnswerSpec(
        answer_type="seconds",
        value=round(seconds, 3),
        answer_bucket=next(
            (bucket for threshold, bucket in thresholds if seconds < threshold),
            "ge_1.5s",
        ),
        unit="s",
        tolerance=DURATION_TOLERANCE_S,
    )


def time_comparison(before: float, after: float) -> str:
    if abs(before - after) <= NET_SPLIT_EQUAL_MARGIN_S:
        return "nearly_equal"
    return "first_half_longer" if before > after else "second_half_longer"


@dataclass
class PointQuestions:
    plan: QuestionPlan
    index: FactIndex
    point: Record
    clip: Record
    events: list[FactRecord]
    event_frames: dict[int, int]
    labels: dict[int, Record]

    @property
    def fps(self) -> float:
        return float(self.clip["fps"])

    def frames(self, seconds: float) -> int:
        return round(seconds * self.fps)

    def key(self, qtype: DbQaQuestionType, *events: FactRecord) -> QuestionKey:
        event_ids = tuple(event.subject.source_event_id for event in events)
        if any(source_id is None for source_id in event_ids):
            raise ValueError("A question anchor must identify a source event")
        keys = self.index.keys_by_point[self.point["id"]]
        if len(keys) > 1:
            raise ValueError(
                f"Point {self.point['id']} has conflicting match point keys"
            )
        return QuestionKey(
            self.clip["split"],
            self.clip["clip_id"],
            qtype,
            next(iter(keys), self.point["match_point_key"]),
            tuple(source_id for source_id in event_ids if source_id is not None),
        )

    def skip(
        self, key: QuestionKey, reason: str, records: Sequence[FactRecord] = ()
    ) -> None:
        self.plan.exclusions.append(Exclusion(key, reason, tuple(records)))

    def fact(
        self, key: QuestionKey, selection: Selection, anchor: Sequence[FactRecord] = ()
    ) -> AdoptedFact | None:
        if selection.fact is None:
            assert selection.reason is not None
            self.skip(key, selection.reason, selection.records or anchor)
        return selection.fact

    def add(
        self,
        key: QuestionKey,
        frames: tuple[int, ...],
        start: int,
        stop: int,
        body: str,
        answer: AnswerSpec,
        facts: Sequence[AdoptedFact],
        *,
        dense: tuple[tuple[int, int], ...] = (),
        extend: bool = False,
    ) -> None:
        start = max(0, start)
        if not extend:
            stop = min(self.clip["num_frames"], stop)
        if any(
            frame < start or frame >= min(stop, self.clip["num_frames"])
            for frame in frames
        ):
            self.skip(
                key, "target_outside_video_window", [fact.original for fact in facts]
            )
            return
        self.plan.questions.append(
            Draft(
                key,
                self.clip["id"],
                frames,
                start,
                stop,
                dense,
                body,
                answer,
                tuple({fact.original.id: fact for fact in facts}.values()),
            )
        )

    def contact(self, event: FactRecord, kind: AdoptedFact) -> None:
        key = self.key("contact_classification", event)
        event_id = event.subject.event_id
        frame = event.subject.frame
        assert event_id is not None and frame is not None
        subtype = self.fact(
            key, self.index.event(event_id, FactKind.CONTACT_SUBTYPE), (event,)
        )
        if subtype is None:
            return
        if (kind.value, subtype.value) not in _CONTACT_LABELS:
            self.skip(
                key,
                "answer_outside_question_vocabulary",
                (kind.original, subtype.original),
            )
            return
        start = max(0, frame - self.frames(1.0))
        relative = (frame - start) / self.fps
        self.add(
            key,
            (frame,),
            start,
            frame + self.frames(1.0) + 1,
            f"Classify the contact in this soft tennis clip at {relative:.3f} s "
            f"from the first displayed frame. {_CONTACT_LABELS_PROMPT}. "
            "Return JSON with status, kind, and subtype.",
            AnswerSpec(
                answer_type="contact_a1",
                value={
                    "status": "resolved",
                    "kind": kind.value,
                    "subtype": subtype.value,
                },
                answer_bucket=f"{kind.value}/{subtype.value}",
            ),
            (kind, subtype),
        )

    def positions(self, event: FactRecord, shot: AdoptedFact) -> None:
        key = self.key("net_zone_player_count", event)
        event_id = event.subject.event_id
        frame = event.subject.frame
        assert event_id is not None and frame is not None
        rows = self.index.by_event[event_id, FactKind.PLAYER_POSITION_ZONE]
        groups: dict[tuple[str, str], dict[int, list[FactRecord]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in rows:
            meta = row.metadata or {}
            if meta.get("frame") == frame:
                groups[meta["input_sha256"], meta["phase"]][meta["slot"]].append(row)
        selections = [
            tuple(self.index.choose(group[slot]) for slot in range(4))
            for group in groups.values()
            if group.keys() == {0, 1, 2, 3}
        ]
        if not selections:
            self.skip(key, "position_slots_incomplete", rows or (event,))
            return
        admitted = [
            tuple(slot.fact for slot in group if slot.fact is not None)
            for group in selections
        ]
        complete = [zones for zones in admitted if len(zones) == 4]
        if not complete:
            for group in selections:
                for slot in group:
                    self.fact(key, slot, (event,))
            return
        if len(complete) > 1:
            self.skip(
                key,
                "position_input_ambiguous",
                [fact.original for group in complete for fact in group],
            )
            return
        [zones] = complete
        count = sum(fact.value == "net_to_service_line" for fact in zones)
        start = max(0, frame - self.frames(0.5))
        self.add(
            key,
            (frame,),
            start,
            frame + self.frames(0.5) + 1,
            f"At the shot contact at {(frame - start) / self.fps:.3f} s from the start of this clip, "
            "how many players in total are positioned between the net and the "
            "service lines? Answer with an integer.",
            AnswerSpec(answer_type="integer", value=count, answer_bucket=str(count)),
            (shot, *zones),
        )

    def geometry(self, event: FactRecord, shot: AdoptedFact) -> None:
        event_id = event.subject.event_id
        frame = event.subject.frame
        assert event_id is not None and frame is not None
        course_key, line_key, dur_key, split_key, fixed_key = (
            self.key(name, event) for name in _GEOMETRY_QUESTIONS
        )
        course = self.fact(
            course_key, self.index.event(event_id, FactKind.LANDING_COURSE), (event,)
        )
        bounce_selection = self.index.event(event_id, FactKind.FIRST_BOUNCE)
        bounce = bounce_selection.fact
        if bounce is None:
            for key in (line_key, dur_key, split_key, fixed_key):
                self.fact(key, bounce_selection, (event,))
            if course is not None:
                self.fact(course_key, bounce_selection, (event,))
            return

        bounce_frame = int(bounce.value["frame"])
        dt = float(bounce.value["time_s"]) - frame / self.fps
        if dt <= 0 or bounce_frame <= frame:
            for key in (course_key, line_key, dur_key, split_key, fixed_key):
                self.skip(key, "bounce_not_after_shot", (bounce.original, event))
            return
        long_start = max(0, frame - self.frames(0.3))
        long_stop = bounce_frame + self.frames(0.3) + 1
        long_rel = (frame - long_start) / self.fps

        if course is not None:
            allowed = ("crosscourt", "down_the_line")
            if course.value in allowed:
                self.add(
                    course_key,
                    (frame, bounce_frame),
                    long_start,
                    long_stop,
                    f"Is the shot hit at {long_rel:.3f} s crosscourt or down_the_line? "
                    "Answer with crosscourt or down_the_line.",
                    _enum(course.value, allowed),
                    (shot, course, bounce),
                )
            else:
                self.skip(
                    course_key, "answer_outside_question_vocabulary", (course.original,)
                )

        line = self.fact(
            line_key, self.index.event(event_id, FactKind.LANDING_RESULT), (event,)
        )
        near_start = max(0, frame - self.frames(0.2))
        near_rel = (frame - near_start) / self.fps
        if line is not None:
            if line.value in LINE_ANSWERS:
                self.add(
                    line_key,
                    (frame, bounce_frame),
                    near_start,
                    bounce_frame + self.frames(0.5) + 1,
                    f"Where does the shot at {near_rel:.3f} s first land? "
                    "Answer with in, out_long, out_wide, or out_both (long and wide).",
                    _enum(line.value, LINE_ANSWERS),
                    (shot, line, bounce),
                    dense=(
                        (
                            bounce_frame - self.frames(0.35),
                            bounce_frame + self.frames(0.35),
                        ),
                    ),
                )
            else:
                self.skip(
                    line_key, "answer_outside_question_vocabulary", (line.original,)
                )

        self.add(
            dur_key,
            (frame, bounce_frame),
            long_start,
            long_stop,
            f"How many seconds elapse from the shot contact at {long_rel:.3f} s "
            "to its first bounce? Answer in seconds as a decimal number.",
            _duration(dt),
            (shot, bounce),
        )

        crossing = self.fact(
            split_key, self.index.event(event_id, FactKind.NET_CROSSING_TIME), (event,)
        )
        if crossing is not None:
            before = float(crossing.value) - frame / self.fps
            after = float(bounce.value["time_s"]) - float(crossing.value)
            if before > 0 and after > 0:
                self.add(
                    split_key,
                    (frame, bounce_frame),
                    near_start,
                    long_stop,
                    f"For the shot at {near_rel:.3f} s, compare the travel time from contact "
                    "to the net plane versus from the net plane to the first bounce. "
                    "Answer with first_half_longer, second_half_longer, or nearly_equal.",
                    _enum(
                        time_comparison(before, after),
                        ("first_half_longer", "second_half_longer", "nearly_equal"),
                    ),
                    (shot, bounce, crossing),
                )
            else:
                self.skip(
                    split_key,
                    "net_crossing_outside_shot_to_bounce",
                    (crossing.original, bounce.original),
                )

        fixed_start = max(0, frame - self.frames(FIXED_BOUNCE_WINDOW_BEFORE_S))
        fixed_stop = min(
            self.clip["num_frames"],
            frame + self.frames(FIXED_BOUNCE_WINDOW_AFTER_S) + 1,
        )
        window_end = (fixed_stop - 1 - frame) / self.fps
        if abs(dt - window_end) <= FIXED_BOUNCE_BOUNDARY_MARGIN_S:
            self.skip(fixed_key, "fixed_window_boundary_margin", (bounce.original,))
        else:
            answer = "inside_window" if dt < window_end else "after_window"
            self.add(
                fixed_key,
                (frame,),
                fixed_start,
                fixed_stop,
                f"For the shot hit at {(frame - fixed_start) / self.fps:.3f} s, does its first bounce "
                "occur within this displayed clip window or after the window ends? "
                "Answer with inside_window or after_window.",
                _enum(answer, ("inside_window", "after_window")),
                (shot, bounce),
            )

    def serves(self, event: FactRecord, shot: AdoptedFact) -> None:
        key = self.key("serve_result", event)
        event_id = event.subject.event_id
        frame = event.subject.frame
        assert event_id is not None and frame is not None
        selection = self.index.event(event_id, FactKind.SERVE_RESULT)
        if not selection.records:
            return
        result = self.fact(key, selection)
        if result is None:
            return
        allowed = ("in", "fault", "let")
        evidence_end = frame + self.frames(2)
        for later in self.events:
            later_frame = later.subject.frame
            if later_frame is None or later_frame <= frame:
                continue
            adopted = self.index.adopted.get(later.id)
            if adopted is not None:
                evidence_end = max(evidence_end, later_frame)
                if adopted.value == "shot":
                    break
        start = max(0, frame - self.frames(0.5))
        stop = min(self.clip["num_frames"], evidence_end + self.frames(1) + 1)
        self.add(
            key,
            (frame,),
            start,
            stop,
            f"What is the outcome of the serve hit at {(frame - start) / self.fps:.3f} s? "
            "Answer with in, fault, or let.",
            _enum(result.value, allowed),
            (shot, result),
            dense=((frame, min(stop - 1, evidence_end)),),
        )

    def rally(self, coverage: Sequence[Sequence[int]]) -> None:
        count_key = self.key("interval_shot_count")
        last_by_side: dict[int, tuple[FactRecord, tuple[AdoptedFact, ...]]] = {}
        previous_between: dict[int, list[AdoptedFact]] = defaultdict(list)
        rally_shots: list[FactRecord] = []
        rally_facts: list[AdoptedFact] = []
        rally_unseen: list[FactRecord] = []
        has_serve = False

        for event in self.events:
            event_id, frame = event.subject.event_id, event.subject.frame
            assert event_id is not None and frame is not None
            kind = self.index.adopted.get(event.id)
            if kind is None:
                self.skip(
                    self.key("contact_classification", event),
                    "fact_unavailable",
                    (event,),
                )
                if event.decision != Decision.NOT_APPLICABLE:
                    for qtype in (
                        *_SHOT_QUESTIONS,
                        "serve_result",
                        "same_player_pair_comparison",
                    ):
                        self.skip(self.key(qtype, event), "fact_unavailable", (event,))
                    rally_unseen.append(event)
                    last_by_side.clear()
                    previous_between.clear()
                continue
            self.contact(event, kind)
            if kind.value != "shot":
                rally_facts.append(kind)
                for between in previous_between.values():
                    between.append(kind)
                continue

            self.positions(event, kind)
            self.geometry(event, kind)
            self.serves(event, kind)
            pair_key = self.key("same_player_pair_comparison", event)
            subtype = self.fact(
                pair_key, self.index.event(event_id, FactKind.CONTACT_SUBTYPE), (event,)
            )
            if subtype is None:
                rally_unseen.extend(
                    self.index.by_event[event_id, FactKind.CONTACT_SUBTYPE] or (event,)
                )
                last_by_side.clear()
                previous_between.clear()
                continue
            if subtype.value in SERVE_SUBTYPES:
                last_by_side.clear()
                previous_between.clear()
                rally_shots.clear()
                rally_facts.clear()
                rally_unseen.clear()
                has_serve = True
            rally_shots.append(event)
            rally_facts.extend((kind, subtype))

            side = self.fact(
                pair_key,
                self.index.event(event_id, FactKind.CONTACT_COURT_SIDE),
                (event,),
            )
            if side is None:
                last_by_side.clear()
                previous_between.clear()
                continue
            side_value = int(side.value)
            for other, between in previous_between.items():
                if other != side_value:
                    between.extend((kind, subtype, side))
            prior = last_by_side.pop(side_value, None)
            between = previous_between.pop(side_value, [])
            hitter = self.fact(
                pair_key, self.index.event(event_id, FactKind.SHOT_HITTER), (event,)
            )
            if hitter is None:
                continue
            maps = self.index.identities[self.clip["id"], int(hitter.value)]
            matching = [
                row
                for row in maps
                if row.subject.frame is not None
                and row.subject.end_frame is not None
                and row.subject.frame <= frame < row.subject.end_frame
            ]
            player = self.fact(pair_key, self.index.choose(matching), (event,))
            if player is None:
                continue
            evidence = (kind, subtype, side, hitter, player)
            last_by_side[side_value] = (event, evidence)
            previous_between[side_value] = []
            if prior is not None:
                self.pair(prior, event, evidence, between)

        if not has_serve:
            self.skip(count_key, "rally_start_unavailable", rally_unseen)
        elif len(rally_shots) < 2:
            self.skip(count_key, "rally_too_short", rally_unseen or rally_shots)
        else:
            first, last = rally_shots[0].subject.frame, rally_shots[-1].subject.frame
            assert first is not None and last is not None
            if rally_unseen:
                self.skip(count_key, "rally_contact_unavailable", rally_unseen)
            elif not interval_in_coverage(first, last + 1, coverage):
                self.skip(count_key, "rally_coverage_gap", rally_shots)
            else:
                count = len(rally_shots)
                self.add(
                    count_key,
                    (first, last),
                    first - self.frames(0.5),
                    last + self.frames(0.5) + 1,
                    "How many shots (including the serve that started this rally) "
                    "are hit during this marked rally interval? Answer with an integer.",
                    AnswerSpec(
                        answer_type="integer",
                        value=count,
                        answer_bucket=f"{count}_shots",
                    ),
                    [
                        fact
                        for fact in rally_facts
                        if fact.original.subject.frame is not None
                        and first <= fact.original.subject.frame <= last
                    ],
                )

    def pair(
        self,
        prior: tuple[FactRecord, tuple[AdoptedFact, ...]],
        event: FactRecord,
        evidence: tuple[AdoptedFact, ...],
        between: Sequence[AdoptedFact],
    ) -> None:
        previous, earlier = prior
        first, last = previous.subject.frame, event.subject.frame
        assert first is not None and last is not None
        key = self.key("same_player_pair_comparison", previous, event)
        if last <= first:
            self.skip(key, "pair_window_order_unresolved", (previous, event))
            return
        half_second = self.frames(0.5)
        start = max(0, first - half_second)
        answer = "same_player" if earlier[-1].value == evidence[-1].value else "partner"
        self.add(
            key,
            (first, last),
            start,
            last + half_second + 1,
            f"Consider the two marked same-side shots at {(first - start) / self.fps:.3f} s "
            f"and {(last - start) / self.fps:.3f} s from the start of this clip. "
            "Were they hit by the same player or by their doubles partner? "
            "Answer with same_player or partner.",
            _enum(answer, ("same_player", "partner")),
            (*earlier, *evidence, *between),
            dense=(
                (first - half_second, first + half_second),
                (last - half_second, last + half_second),
            ),
        )

    def outcomes(self) -> None:
        cause_key = self.key("point_terminal_cause")
        cause = self.fact(
            cause_key, self.index.point(self.point["id"], FactKind.TERMINAL_CAUSE)
        )
        term = self.point.get("end_frame")
        deciding_id = self.point.get("evidence_json", {}).get(
            "deciding_contact_ball_event_id"
        )
        if cause is not None:
            subject = cause.original.subject
            term = subject.frame
            if cause.original.source.table == _GT_LABELS:
                deciding_id = self.labels[cause.original.source.row_id].get(
                    "deciding_contact_event_id"
                )
        # A saved point cause can lack an exact terminal frame. The clip end is a
        # presentation anchor in that case, without asserting an event at that time.
        if term is None:
            term = self.clip["num_frames"] - 1
        deciding = min(
            term, self.event_frames.get(deciding_id, max(0, term - self.frames(1.5)))
        )
        if cause is not None:
            design = VIDEO_DESIGN_BY_QUESTION_TYPE["point_terminal_cause"]
            self.add(
                cause_key,
                (deciding, term),
                deciding - self.frames(1.5),
                term + self.frames(design.post_terminal_reaction_sec) + 1,
                f"How did this point end? Answer with one of {', '.join(TERMINAL_ANSWERS)}.",
                _enum(cause.value, TERMINAL_ANSWERS),
                (cause,),
                dense=((deciding, term + self.frames(0.5)),),
                extend=True,
            )

        winner_key = self.key("point_winner_side")
        winner = self.fact(
            winner_key, self.index.point(self.point["id"], FactKind.POINT_WINNER)
        )
        server = self.fact(
            winner_key, self.index.point(self.point["id"], FactKind.POINT_SERVER_TEAM)
        )
        if winner is None or server is None:
            return
        opening = self.point.get("start_frame")
        start = opening if opening is not None else 0
        design = VIDEO_DESIGN_BY_QUESTION_TYPE["point_winner_side"]
        answer = "serving_side" if winner.value == server.value else "receiving_side"
        self.add(
            winner_key,
            (start, term),
            start,
            term + self.frames(design.post_terminal_reaction_sec) + 1,
            "Which side won this point, the serving_side or the receiving_side? "
            "Consider the rally outcome and post-point player reactions. "
            "Answer with serving_side or receiving_side.",
            _enum(answer, ("serving_side", "receiving_side")),
            (winner, server),
            dense=(
                (start, min(term, start + self.frames(1.5))),
                (max(start, deciding), term + self.frames(1.0)),
                (
                    term + self.frames(1.0),
                    term + self.frames(design.post_terminal_reaction_sec),
                ),
            ),
            extend=True,
        )


_CONTACT_LABELS = frozenset(
    (kind, EVENT_SUBTYPES_V4[index])
    for kind, indices in zip(EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True)
    for index in indices
)


def plan_questions(
    tables: Tables,
    ledger: FactLedger,
    reading: FactReading,
    gt_release_id: int | None,
    *,
    allowed_splits: Sequence[SplitName] = ("train", "val"),
) -> QuestionPlan:
    """Apply the shared question conditions before camera and frame sampling."""
    if not set(allowed_splits) <= {"train", "val"}:
        raise ValueError("QA questions are restricted to train and val")
    if (
        reading.mode not in (ReadingMode.STRICT, ReadingMode.TEACHER)
        or reading.scope != ledger.scope
    ):
        raise ValueError("QA planning requires the ledger's strict or teacher reading")
    index = FactIndex(ledger, reading, tables, gt_release_id)
    clips = {row["id"]: row for row in tables["clips"]}
    labels = {row["id"]: row for row in tables.get(_GT_LABELS, ())}
    event_frames = {row["id"]: row["frame"] for row in tables["ball_events"]}
    streams = {
        row["clip_id"]: row["coverage"] for row in tables.get("event_streams", ())
    }
    plan = QuestionPlan()
    for point in tables["points"]:
        clip = clips[point["clip_id"]]
        if clip["split"] not in allowed_splits:
            continue
        if not point["match_point_key"] and not index.keys_by_point[point["id"]]:
            continue
        events = sorted(
            index.by_point[point["id"], FactKind.CONTACT_KIND],
            key=lambda row: (row.subject.frame, row.source.row_id),
        )
        builder = PointQuestions(plan, index, point, clip, events, event_frames, labels)
        builder.rally(streams.get(clip["id"], ()))
        builder.outcomes()
    return plan
