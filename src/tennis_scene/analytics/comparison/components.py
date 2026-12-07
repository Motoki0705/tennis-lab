"""Measure the automatic components on the original benchmark splits."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tennis_scene.analytics.comparison.inputs import (
    CONTACT_KINDS,
    clip_ids,
    clip_translation,
)
from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.geometry_v4 import SPLIT_COUNTS
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.outcome_gt.line_calls import (
    DECISIVE_CALLS,
    REFERENCE_SOURCES,
    Reference,
    geometry_call,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import GT_FAULT_CAUSES
from src.tennis_scene.analytics.point_outcome.auto_point import (
    BoundaryKind,
    stored_outcome,
)
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.score_candidates import ScoreTransition
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    match_serves,
    observed_point_index,
)
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_inputs import StatisticsInput
from src.tennis_scene.analytics.statistics_outcome_gt import (
    OutcomeGtPolicy,
    PointOutcomeGt,
    select_outcome_gt,
)
from src.tennis_scene.analytics.visual_labels import VisualLabel
from src.tennis_scene.human_annotation.project import count_from_dict


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def match_counts(reference: int, predicted: int, matched: int) -> Row:
    return {
        "reference": reference,
        "predicted": predicted,
        "matched": matched,
        "recall": _rate(matched, reference),
        "precision": _rate(matched, predicted),
        "f1": _rate(2 * matched, reference + predicted),
    }


def accuracy(pairs: Iterable[tuple[Any, Any]]) -> Row:
    """Keep missing observations in the reference denominator."""
    counts: Counter[str] = Counter()
    for truth, predicted in pairs:
        if truth in (None, "unknown"):
            continue
        counts["reference"] += 1
        if predicted in (None, "unknown"):
            counts["missing"] += 1
        else:
            counts["correct" if truth == predicted else "wrong"] += 1
    return _accuracy_from_counts(
        counts["reference"], counts["correct"], counts["wrong"]
    )


def _accuracy_from_counts(reference: int, correct: int, wrong: int) -> Row:
    return {
        "reference": reference,
        "correct": correct,
        "wrong": wrong,
        "missing": reference - correct - wrong,
        "coverage": _rate(correct + wrong, reference),
        "accuracy_resolved": _rate(correct, correct + wrong),
        "accuracy_all": _rate(correct, reference),
    }


def _interval_overlaps(
    reference: Row, predictions: Sequence[Row], field: str
) -> Iterable[tuple[str, int]]:
    for row in predictions:
        start = max(reference["start_frame"], row["start_frame"])
        end = min(reference["end_frame"], row["end_frame"])
        if end > start and row[field] is not None:
            yield row[field], end - start


def _interval_pairs(
    gt: Tables,
    predicted: Tables,
    table: str,
    key: str,
    field: str,
) -> Iterable[tuple[str, str, int, list[tuple[str, int]]]]:
    translation = clip_translation(gt, predicted)
    split = {row["id"]: row["split"] for row in gt["clips"]}
    grouped: dict[tuple[int, Any], list[Row]] = {}
    for row in predicted[table]:
        grouped.setdefault((row["clip_id"], row[key]), []).append(row)
    for ref in gt[table]:
        if ref[field] is None:
            continue
        length = ref["end_frame"] - ref["start_frame"]
        predictions = grouped.get((translation[ref["clip_id"]], ref[key]), ())
        overlap = list(_interval_overlaps(ref, predictions, field))
        if sum(weight for _, weight in overlap) > length:
            raise ValueError(f"Overlapping {table} observations in the comparison")
        yield split[ref["clip_id"]], ref[field], length, overlap


def training_identity_assignment(overlaps: Counter[tuple[str, str]]) -> dict[str, str]:
    """Align anonymous IDs on train. Leave tied assignments unresolved."""
    if not overlaps:
        return {}
    pred, ref = (sorted({pair[axis] for pair in overlaps}) for axis in (0, 1))
    weights = np.array([[overlaps[p, r] for r in ref] for p in pred], dtype=np.int64)
    left, right = linear_sum_assignment(weights, maximize=True)
    optimum = weights[left, right].sum()
    mapping = {}
    for i, j in zip(left, right, strict=True):
        if weights[i, j] <= 0:
            continue
        alternative = weights.copy()
        alternative[i, j] = 0
        a, b = linear_sum_assignment(alternative, maximize=True)
        if alternative[a, b].sum() < optimum:
            mapping[pred[i]] = ref[j]
    return mapping


def identity_accuracy(gt: Tables, predicted: Tables) -> tuple[dict[str, str], Row]:
    tracks = list(
        _interval_pairs(
            gt, predicted, "player_identity_maps", "local_player_id", "global_player_id"
        )
    )
    train: Counter[tuple[str, str]] = Counter()
    for split, truth, _, intervals in tracks:
        if split == "train":
            for name, weight in intervals:
                train[name, truth] += weight
    mapping = training_identity_assignment(train)
    teams = list(
        _interval_pairs(
            gt, predicted, "team_pair_assignments", "court_side", "scoring_team"
        )
    )

    def counts(
        rows: Iterable[tuple[str, str, int, list[tuple[str, int]]]],
        lookup: dict[str, str],
        split: str,
    ) -> Row:
        reference = correct = wrong = 0
        for name, truth, length, intervals in rows:
            if name != split:
                continue
            reference += length
            for predicted_name, weight in intervals:
                aligned = lookup.get(predicted_name)
                if aligned == truth:
                    correct += weight
                elif aligned is not None:
                    wrong += weight
        return _accuracy_from_counts(reference, correct, wrong)

    return mapping, {
        split: {
            "player_track_frames": counts(tracks, mapping, split),
            "court_side_frames": counts(teams, {"A": "A", "B": "B"}, split),
        }
        for split in SPLIT_COUNTS
    }


def _hitter_predictions(tables: Tables) -> dict[int, Row]:
    return {
        row["ball_event_id"]: row
        for row in tables["shot_hitter_estimates"]
        if row["rule_version"] == DEFAULT_THRESHOLDS.rule_version
        and row["resolution_status"] == "resolved"
    }


def bind_hitter_labels(
    gt: Tables,
    labels: dict[tuple[str, str], VisualLabel],
) -> list[tuple[VisualLabel, Row]]:
    names = clip_ids(gt)
    events = {
        (names[event["clip_id"]], event["source_event_id"]): event
        for event in gt["ball_events"]
        if statistically_eligible(event) and event["kind"] == "shot"
    }
    splits = {row["clip_id"]: row["split"] for row in gt["clips"]}
    expected = {key for key in events if splits[key[0]] in ("val", "test")}
    if labels.keys() != expected:
        raise ValueError(
            "Hitter reference must cover the eligible annotated val and test shots"
        )
    for key, label in labels.items():
        event = events[key]
        if (label.frame, label.subtype) != (event["frame"], event["subtype"]):
            raise ValueError(
                f"Hitter reference disagrees with the pinned annotation: {key}"
            )
    return [(label, events[key]) for key, label in labels.items()]


def hitter_accuracy(
    gt: Tables,
    auto: Tables,
    matches: dict[int, int],
    labeled_shots: Sequence[tuple[VisualLabel, Row]],
) -> Row:
    annotation, automatic = _hitter_predictions(gt), _hitter_predictions(auto)
    rows: dict[str, list[tuple[int | None, Row, Row, bool]]] = {"val": [], "test": []}
    for label, event in labeled_shots:
        rows[label.split].append(
            (
                label.gt_local_player_id,
                annotation.get(event["id"], {}),
                automatic.get(matches.get(event["id"], -1), {}),
                event["id"] in matches,
            )
        )
    return {
        "train": {"status": "unavailable", "reason": "no_visual_hitter_reference"},
        **{
            split: {
                "annotated_events": accuracy(
                    (truth, pred.get("local_player_id")) for truth, pred, _, _ in group
                ),
                "rule_events": accuracy(
                    (truth, pred.get("local_player_id")) for truth, _, pred, _ in group
                ),
                "rule_events_matched_only": accuracy(
                    (truth, pred.get("local_player_id"))
                    for truth, _, pred, matched in group
                    if matched
                ),
            }
            for split, group in rows.items()
        },
    }


def line_accuracy(
    references: Sequence[Reference],
    matched: dict[int, int] | None,
    target: StatisticsInput,
) -> Row:
    contacts = {row.id: row for row in target.contacts}
    result = {}
    for split in SPLIT_COUNTS:
        sources = {}
        for source in REFERENCE_SOURCES:
            decisions = []
            for ref in references:
                if (ref.split, ref.source) != (split, source):
                    continue
                key = ref.contact.id if matched is None else matched.get(ref.contact.id)
                observed = contacts.get(key) if key is not None else None
                if observed is None:
                    call = "contact_unmatched"
                elif observed.exclusion is not None:
                    call = "contact_excluded"
                else:
                    call = geometry_call(observed)
                decisions.append((ref.label, call))
            sources[source] = {
                "in_out": accuracy(
                    (truth == "in", (call == "in") if call in DECISIVE_CALLS else None)
                    for truth, call in decisions
                ),
                "exact_call": accuracy(
                    (truth, call if call in DECISIVE_CALLS else None)
                    for truth, call in decisions
                ),
                "confusion": [
                    {"truth": truth, "call": call, "count": count}
                    for (truth, call), count in sorted(Counter(decisions).items())
                ],
            }
        result[split] = sources
    return result


def event_accuracy(gt: Tables, auto: Tables, matches: dict[int, int]) -> Row:
    def eligible(tables: Tables) -> dict[tuple[str, str], list[Row]]:
        split = {row["id"]: row["split"] for row in tables["clips"]}
        result: dict[tuple[str, str], list[Row]] = {}
        for event in tables["ball_events"]:
            if statistically_eligible(event):
                result.setdefault((split[event["clip_id"]], event["kind"]), []).append(
                    event
                )
        return result

    reference, predicted = eligible(gt), eligible(auto)
    return {
        split: {
            **{
                kind: match_counts(
                    len(truth),
                    len(predicted.get((split, kind), ())),
                    sum(event["id"] in matches for event in truth),
                )
                for kind in CONTACT_KINDS
                for truth in (reference.get((split, kind), ()),)
            },
            "detailed_subtypes": {
                "status": "unavailable",
                "reason": "rule_produces_only_shot_bounce_net",
            },
        }
        for split in SPLIT_COUNTS
    }


def _score_accuracy(
    pairs: Sequence[tuple[Row, Row | None, str | None]], phase: str
) -> Row:
    covered = singleton = unique_correct = unique_games_correct = 0
    candidate_sizes: Counter[int] = Counter()
    holds: Counter[str] = Counter()
    for truth, predicted, hold in pairs:
        expected = count_from_dict(truth[f"score_{phase}_json"])
        evidence: Row = (
            predicted["evidence_json"][SCORE_EVIDENCE]
            if predicted is not None
            else {"transitions": [], "hold_reason": hold}
        )
        edges = (ScoreTransition.from_record(edge) for edge in evidence["transitions"])
        counts = {getattr(edge, phase).position.count for edge in edges}
        covered += expected in counts
        singleton += len(counts) == 1
        unique_correct += counts == {expected}
        unique_games_correct += {count.games for count in counts} == {expected.games}
        candidate_sizes[len(counts)] += 1
        if evidence["hold_reason"] is not None:
            holds[evidence["hold_reason"]] += 1
    return {
        "reference": len(pairs),
        "contains_reference": covered,
        "singleton": singleton,
        "singleton_correct": unique_correct,
        "singleton_games_correct": unique_games_correct,
        "candidate_sizes": dict(sorted(candidate_sizes.items())),
        "holds_by_reason": dict(sorted(holds.items())),
    }


def _match_point(
    points: Sequence[Row],
    label: PointOutcomeGt | None,
    frames: dict[int, int],
    boundaries: BoundaryKind,
) -> tuple[Row | None, str | None]:
    if boundaries == "oracle_clip":
        [point] = points
        return point, None
    # Timing is used for point alignment, independently of whether the label's
    # outcome or serve result is admitted by the reporting policy.
    first = label.attempts[0]["ball_event_id"] if label and label.attempts else None
    opening = frames[first] if first is not None else None
    terminal = label.label["terminal_frame"] if label is not None else None
    index = observed_point_index(
        ((row["start_frame"], row["end_frame"]) for row in points), opening, terminal
    )
    if index is not None:
        return points[index], None
    if opening is None and terminal is None:
        return None, "reference_point_frame_missing"
    return None, "observed_point_does_not_contain_reference_frame"


def point_score_accuracy(
    gt: Tables, auto: Tables, policy: OutcomeGtPolicy, *, boundaries: BoundaryKind
) -> Row:
    target = group_rows(
        sorted(auto["points"], key=lambda row: row["start_frame"]), "clip_id"
    )
    clips = {row["id"]: row for row in gt["clips"]}
    translate = clip_translation(gt, auto)
    gt_outcomes = select_outcome_gt(gt, policy)
    prediction = {
        row["id"]: stored_outcome(row) for row in auto["point_outcome_predictions"]
    }
    gt_frames = {row["id"]: row["frame"] for row in gt["ball_events"]}
    auto_frames = {row["id"]: row["frame"] for row in auto["ball_events"]}
    auto_attempts = group_rows(auto["serve_attempts"], "clip_id")
    counts = {}
    for split in ("overall", *SPLIT_COUNTS):
        clip_groups = [
            (row, target.get(translate[row["clip_id"]], []))
            for row in gt["points"]
            if split == "overall" or clips[row["clip_id"]]["split"] == split
        ]
        pairs = [
            (
                row,
                *_match_point(points, gt_outcomes.get(row["id"]), gt_frames, boundaries),
            )
            for row, points in clip_groups
        ]
        compared = [
            (
                gt_outcomes.get(truth["id"]),
                prediction[auto_point["outcome_prediction_id"]]
                if auto_point is not None
                else None,
            )
            for truth, auto_point, _ in pairs
        ]
        attempts: list[tuple[Row, Row]] = []
        num_predicted = 0
        for truth, _, _ in pairs:
            label = gt_outcomes.get(truth["id"])
            reference = (
                label.attempts if label is not None and label.hold is None else ()
            )
            # All Auto attempts in a reviewed clip belong to the precision denominator.
            predicted = (
                auto_attempts.get(translate[truth["clip_id"]], ())
                if label is not None and label.hold is None
                else ()
            )
            num_predicted += len(predicted)
            mapping = match_serves(
                [
                    gt_frames[row["ball_event_id"]]
                    if row["ball_event_id"] is not None
                    else None
                    for row in reference
                ],
                [auto_frames[row["ball_event_id"]] for row in predicted],
                int(SERVE_MATCH_WINDOW_S * clips[truth["clip_id"]]["fps"]),
            )
            attempts.extend(
                (row, predicted[mapping[index]] if index in mapping else {})
                for index, row in enumerate(reference)
            )
        counts[split] = {
            "points_per_clip": dict(
                sorted(Counter(len(group) for _, group in clip_groups).items())
            ),
            "point_alignment": {
                "matched": sum(point is not None for _, point, _ in pairs),
                "holds_by_reason": dict(
                    sorted(Counter(
                        hold for _, _, hold in pairs if hold is not None
                    ).items())
                ),
            },
            "winner_team": accuracy(
                (
                    truth["winner_team"],
                    point["winner_team"] if point is not None else None,
                )
                for truth, point, _ in pairs
            ),
            "server_team": accuracy(
                (
                    truth["server_team"],
                    point["server_team"] if point is not None else None,
                )
                for truth, point, _ in pairs
            ),
            "terminal_cause": accuracy(
                (
                    label.cause if label is not None else None,
                    outcome.terminal_cause if outcome is not None else None,
                )
                for label, outcome in compared
            ),
            "serve_attempts": {
                **match_counts(
                    len(attempts),
                    num_predicted,
                    sum(bool(predicted) for _, predicted in attempts),
                ),
                "result": accuracy(
                    (
                        row["result"] if row["result_basis"] != "unknown" else None,
                        pred.get("result"),
                    )
                    for row, pred in attempts
                ),
                "number": accuracy(
                    (row["serve_number"], pred.get("serve_number"))
                    for row, pred in attempts
                ),
                "fault_cause": accuracy(
                    (row["fault_cause"], GT_FAULT_CAUSES.get(pred.get("fault_cause")))
                    for row, pred in attempts
                ),
            },
            "score_before": _score_accuracy(pairs, "before"),
            "score_after": _score_accuracy(pairs, "after"),
        }
    return counts


def score_ledger_holds(tables: Tables) -> Row:
    """Report each stop with its clip and count the interrupted suffix."""
    groups = group_rows(tables["points"], "clip_id")
    stops = []
    interrupted = 0
    for clip in sorted(
        tables["clips"], key=lambda row: (row["global_start_sec"], row["clip_id"])
    ):
        points = sorted(groups.get(clip["id"], ()), key=lambda row: row["start_frame"])
        evidence = [
            (point["point_key"], point["evidence_json"][SCORE_EVIDENCE])
            for point in points
        ] or [(None, clip["metadata_json"][SCORE_EVIDENCE])]
        for point_key, score in evidence:
            reason = score["hold_reason"]
            if reason == "score_chain_interrupted":
                interrupted += 1
            elif reason is not None:
                stops.append(
                    {
                        "clip_id": clip["clip_id"],
                        "point_key": point_key,
                        "split": clip["split"],
                        "reason": reason,
                    }
                )
    return {"stops": stops, "interrupted": interrupted}
