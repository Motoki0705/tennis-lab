"""Compare physical point and serve values against the separate V6 GT scope."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any

from src.tennis_scene.analytics.outcome_gt.vocabulary import ServeEvidenceBasis
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    match_serves,
)
from src.tennis_scene.analytics.statistics_attribution import group_rows

Row = dict[str, Any]
SPLITS = ("train", "val", "test")
REVIEWED_SOURCES = ("human_reviewed", "human_corrected")
VISUAL = (ServeEvidenceBasis.VISUAL, ServeEvidenceBasis.ACE)


class Reference:
    def __init__(self, truth: dict[str, list[Row]]) -> None:
        self.clips = {row["clip_id"]: row for row in truth["clips"]}
        self.labels = {row["clip_id"]: row for row in truth["point_outcome_gt_labels"]}
        self.serves = group_rows(truth["point_outcome_gt_serve_attempts"], "label_id")
        self.events = {row["id"]: row for row in truth["ball_events"]}
        self.points = group_rows(truth["points"], "clip_id")

    def grade(
        self,
        clip: Row,
        outcome: Any,
        events: dict[str, int],
        mode: str,
    ) -> Row:
        if clip["split"] not in ("train", "val"):
            raise ValueError("Only development splits can be scored")
        independent_clip = self.clips[clip["clip_id"]]
        ref_clip = independent_clip["id"]
        if any(
            independent_clip[key] != clip[key]
            for key in (
                "split",
                "num_frames",
                "fps",
                "global_start_sec",
                "global_end_sec",
            )
        ):
            raise ValueError("The independent timeline disagrees")
        label = self.labels[ref_clip]
        (score,) = [
            row
            for row in self.points[ref_clip]
            if row["score_source"] == "projects_json"
            and row["score_status"] == "confirmed"
            and row["match_point_key"] == label["match_point_key"]
        ]
        attempts = sorted(
            self.serves[label["id"]], key=lambda row: row["attempt_index"]
        )
        ref_events = [self.events.get(row["ball_event_id"]) for row in attempts]
        first_event = ref_events[0] if ref_events else None
        winner = None
        if (
            first_event is not None
            and first_event["court_side"] in (-1, 1)
            and "human_review_conflict" not in label["evidence_json"]
            and score["winner_team"] in ("A", "B")
            and score["server_team"] in ("A", "B")
        ):
            end = first_event["court_side"]
            winner = end if score["winner_team"] == score["server_team"] else -end
        cause = None
        if (
            label["label_source_kind"] in REVIEWED_SOURCES
            and label["confidence"] == "high"
            and label["winner_consistency"] != "conflict"
            and not label["undetermined_reason"]
            and label["terminal_cause"] not in ("other", "unknown")
            and "human_review_conflict" not in label["evidence_json"]
        ):
            cause = label["terminal_cause"]
        if mode == "reviewed_sequence":
            index = {
                event["source_event_id"]: i
                for i, event in enumerate(ref_events)
                if event is not None
            }
            matched = {
                number: index[item.source_event_id]
                for number, item in enumerate(outcome.serve_attempts)
                if item.source_event_id in index
            }
            if matched.get(0) != 0:
                winner = cause = None
        else:
            matched = {
                prediction: ref
                for ref, prediction in match_serves(
                    [
                        event["frame"] if event is not None else None
                        for event in ref_events
                    ],
                    [events[item.source_event_id] for item in outcome.serve_attempts],
                    round(SERVE_MATCH_WINDOW_S * clip["fps"]),
                ).items()
            }
        graded = []
        for i, item in enumerate(outcome.serve_attempts):
            ref_index = matched.get(i)
            ref = attempts[ref_index] if ref_index is not None else None
            event = ref_events[ref_index] if ref_index is not None else None
            basis = ref["result_basis"] if ref is not None else None
            number = ref["serve_number"] if ref is not None else None
            result = (
                ref["result"]
                if ref is not None and basis != ServeEvidenceBasis.UNKNOWN
                else None
            )
            # A returned serve in reviewed_sequence shares the adopted bounce/return.
            shared_result = (
                basis == ServeEvidenceBasis.RETURNED and mode == "reviewed_sequence"
            )
            prior_are_visual = ref_index is not None and all(
                attempt["result_basis"] in VISUAL for attempt in attempts[:ref_index]
            )
            graded.append(
                {
                    "source_event_id": item.source_event_id,
                    "frame": events[item.source_event_id],
                    "reference_event": event["source_event_id"] if event else None,
                    "reference_frame": event["frame"] if event else None,
                    "reference_basis": basis,
                    "serve_number": compare(
                        item.serve_number,
                        number,
                        "GT_v2",
                        same_source=(
                            mode == "reviewed_sequence" and not prior_are_visual
                        ),
                    ),
                    "serve_result": compare(
                        item.result, result, "GT_v2", same_source=shared_result
                    ),
                }
            )
        return {
            "winner_side": compare(
                outcome.winner_side, winner, "projects_json_with_annotated_opening_end"
            ),
            "terminal_cause": compare(
                outcome.terminal_cause, cause, "GT_v2_human_high"
            ),
            "terminal_gt_context": {
                "source": label["label_source_kind"],
                "confidence": label["confidence"],
                "label": label["terminal_cause"],
                "frame": label["terminal_frame"],
                "rationale": label["rationale"],
                "undetermined_reason": label["undetermined_reason"],
            },
            "serve_attempts": graded,
        }


def compare(predicted: Any, ref: Any, source: str, *, same_source: bool = False) -> Row:
    if predicted in ("unknown", None):
        status = "prediction_unresolved"
    elif ref in ("unknown", None):
        status = "reference_unresolved"
    elif same_source:
        status = "same_source_agrees" if predicted == ref else "same_source_disagrees"
    else:
        status = "correct" if predicted == ref else "wrong"
    return {
        "prediction": predicted,
        "reference": ref,
        "source": source,
        "status": status,
    }


def determined_values(outcome: Any) -> Row:
    result = {
        "winner_side": outcome.winner_side,
        "terminal_cause": outcome.terminal_cause,
    }
    for attempt in outcome.serve_attempts:
        result[f"{attempt.source_event_id}/serve_number"] = attempt.serve_number
        result[f"{attempt.source_event_id}/serve_result"] = attempt.result
    return {
        key: value for key, value in result.items() if value not in (None, "unknown")
    }


def clip_deltas(
    clips: list[Row],
    baseline: dict[int, Row],
    current: dict[int, Row],
    reference: Reference,
    mode: str,
) -> tuple[Row, list[Row]]:
    counts = {
        split: Counter(
            {
                "newly_decided": 0,
                "newly_decided_cause": 0,
                "existing_determination_changed": 0,
                "rule_outcome_changed": 0,
                "new_winner_correct": 0,
                "new_winner_wrong": 0,
                "new_winner_reference_unresolved": 0,
                "restart_relaxed": 0,
                "newly_decided_cause_correct": 0,
                "newly_decided_cause_wrong": 0,
                "newly_decided_cause_reference_unresolved": 0,
            }
        )
        for split in SPLITS
    }
    totals = {
        split: {
            field: Counter()
            for field in (
                "winner_side",
                "terminal_cause",
                "serve_number",
                "serve_result",
            )
        }
        for split in ("train", "val")
    }
    newly_set = {
        split: {field: Counter() for field in totals[split]} for split in totals
    }
    details = []
    for clip in clips:
        clip_id, split = clip["id"], clip["split"]
        old, item = baseline[clip_id], current[clip_id]
        prev, candidate = old["outcome"], item["outcome"]
        old_values, new_values = determined_values(prev), determined_values(candidate)
        new_winner = prev.winner_side is None and candidate.winner_side is not None
        new_cause = (
            prev.terminal_cause == "unknown" and candidate.terminal_cause != "unknown"
        )
        changed_determinations = {
            key: value
            for key, value in old_values.items()
            if new_values.get(key) != value
        }
        changes = prev != candidate
        relaxed = any(row["relaxed"] for row in item["trace"]["restarts"])
        summary = counts[split]
        summary["newly_decided"] += new_winner
        summary["newly_decided_cause"] += new_cause
        summary["existing_determination_changed"] += bool(changed_determinations)
        summary["rule_outcome_changed"] += changes
        summary["restart_relaxed"] += relaxed
        if split == "test":
            continue
        grade = reference.grade(clip, candidate, item["events"], mode)
        if new_winner:
            summary["new_winner_" + grade["winner_side"]["status"]] += 1
        if new_cause:
            summary["newly_decided_cause_" + grade["terminal_cause"]["status"]] += 1
        for field in ("winner_side", "terminal_cause"):
            status = grade[field]["status"]
            totals[split][field][status] += 1
            if field in new_values and old_values.get(field) != new_values[field]:
                newly_set[split][field][status] += 1
        for attempt in grade["serve_attempts"]:
            for field in ("serve_number", "serve_result"):
                key = f"{attempt['source_event_id']}/{field}"
                status = attempt[field]["status"]
                totals[split][field][status] += 1
                if key in new_values and old_values.get(key) != new_values[key]:
                    newly_set[split][field][status] += 1
        if changes or relaxed:
            details.append(
                {
                    "clip_id": clip["clip_id"],
                    "split": split,
                    "baseline": asdict(prev),
                    "variant": asdict(candidate),
                    "restart_trace": item["trace"]["restarts"],
                    "verification": grade,
                    "previous_determinations_changed": changed_determinations,
                    "new_determinations": {
                        key: value
                        for key, value in new_values.items()
                        if key not in old_values
                    },
                    "event_evidence": item["scene"],
                }
            )
    filtered_counts = {
        split: {
            key: value
            for key, value in summary.items()
            if split != "test"
            or not (
                key.startswith("new_winner_") or key.startswith("newly_decided_cause_")
            )
        }
        for split, summary in counts.items()
    }
    return {
        "counts_by_split": filtered_counts,
        "verification_by_split": totals,
        "verification_of_new_or_changed_values": newly_set,
    }, details
