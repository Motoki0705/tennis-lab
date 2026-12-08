"""Run the point rules and compare (A) and (B) on the same score timeline."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np

from src.tennis_scene.analytics.events import stream_coverage
from src.tennis_scene.analytics.geometry import GeometryEvent, MatchFormat
from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES, AnnotatedMatch
from src.tennis_scene.analytics.ingest.score_adapter import (
    POINT_KEY,
    ScoredClip,
    ScoredVideo,
)
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.auto_point import (
    infer_points,
    rule_contacts,
    rule_stream,
)
from src.tennis_scene.analytics.point_outcome.evidence import LINE_GUARD_M
from src.tennis_scene.analytics.point_outcome.ground_truth import GroundTruth
from src.tennis_scene.analytics.point_outcome.inputs import (
    auto_event_provenance,
    auto_point_settings,
    digest_json,
    oracle_events,
    read_observations,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    RULE_VERSION,
    SERVE_LEAD_IN_S,
    SERVE_RESTART_GAP_S,
    InputMode,
    PointOutcome,
    court_side,
    predict_point,
)
from src.tennis_scene.analytics.point_outcome.scoring import (
    POLICIES,
    AnchorPolicy,
    ConfirmedAnchor,
    ScoreChain,
    ScoreInput,
    ScoreState,
    reconstruct_scores,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    CONTACT_TIME_GUARD_FRAMES,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.ball_events.rules import DEFAULT_THRESHOLDS
from src.tennis_scene.human_annotation.project import count_to_dict
from src.utils.tennis_scoring import CourtEnd, match_over

SCORING_VERSION = "score-reconstruction-v1"


@dataclass(frozen=True, slots=True)
class Prediction:
    clip_id: str
    point_key: str
    match_point_key: str | None
    estimator_version: str
    input_mode: InputMode
    input_sha256: str
    provenance: dict[str, Any]
    outcome: PointOutcome
    input_events: tuple[GeometryEvent, ...] = ()


def infer_mode(
    release: AnnotatedMatch,
    match_point_keys: Mapping[str, str | None],
    root: Path,
    manifest: Mapping[str, dict[str, Any]],
    splits: Sequence[str],
    mode: InputMode,
    profile: CourtNetProfile,
    match_format: MatchFormat,
    *,
    code_commit: str,
) -> dict[str, Prediction]:
    predictions: dict[str, Prediction] = {}
    for clip in release.clips:
        if clip.split not in splits:
            continue
        evidence = read_observations(
            root, manifest[clip.clip_id], with_players=mode == "auto_events"
        )
        provenance: dict[str, Any] = {
            "code_commit": code_commit,
            "match_manifest_sha256": release.manifest_sha256,
            "scene_assembly_sha256": evidence.assembly_sha256,
            "clip_id": clip.clip_id,
            "profile": profile.to_record(),
            "match_format": match_format,
            "estimator_version": RULE_VERSION,
            "line_guard_m": LINE_GUARD_M,
            "contact_time_guard_frames": CONTACT_TIME_GUARD_FRAMES,
            "net_plane_guard_m": DEFAULT_THRESHOLDS.net_plane_tolerance_m,
            "serve_lead_in_s": SERVE_LEAD_IN_S,
        }
        if mode == "annotation_oracle":
            events = oracle_events(clip)
            dead_ball_ids = frozenset(
                event.source_event_id
                for event in clip.events
                if not event.adopted
                and event.kind != "unknown"
                and event.evidence["old_in_point"] is False
            )
            provenance.update(
                event_source="annotation",
                event_component_sha256=clip.provenance["event_detection"]["sha256"],
                contact_corroboration=auto_event_provenance(),
                excluded_dead_ball_event_ids=sorted(dead_ball_ids),
            )
            outcome = predict_point(
                evidence.trajectory(clip.coverage),
                events,
                mode=mode,
                profile=profile,
                match_format=match_format,
                dead_ball_ids=dead_ball_ids,
            )
        elif mode == "auto_events":
            # Production Auto ingest runs the same stream and point inference.
            stream = rule_stream(evidence)
            coverage = stream_coverage(stream)
            (inference,) = infer_points(
                evidence.hitter_scene(),
                evidence.trajectory(coverage),
                stream,
                profile=profile,
                match_format=match_format,
                boundaries="oracle_clip",
            )
            provenance.update(
                event_detection=auto_event_provenance(),
                point_event_settings=auto_point_settings(),
                restart_gap_s=SERVE_RESTART_GAP_S,
                raw_events_sha256=digest_json(
                    [asdict(event) for event in rule_contacts(stream, evidence.fps)]
                ),
                coverage_sha256=digest_json(coverage.tolist()),
            )
            events, outcome = inference.events, inference.outcome
        else:
            raise ValueError(f"Unsupported event mode: {mode}")
        predictions[clip.clip_id] = Prediction(
            clip.clip_id,
            POINT_KEY,
            match_point_keys[clip.clip_id],
            RULE_VERSION,
            mode,
            digest_json(provenance),
            provenance,
            outcome,
            events,
        )
    return predictions


def _timeline(
    video: ScoredVideo,
    selected: set[str],
    predictions: Mapping[str, Prediction] | None,
) -> tuple[ScoreInput, ...]:
    seen: set[str] = set()
    rows = []
    opening_slot = True
    for clip in video.clips:
        clip_id, key = clip.annotated_clip.clip_id, clip.match_point_key
        if key is not None:
            if key in seen:
                rows.append(ScoreInput(clip_id, status="duplicate"))
                continue
            seen.add(key)
        if clip_id not in selected:
            rows.append(ScoreInput(clip_id, status="point_missing"))
            opening_slot = False
            continue
        if clip.score_status == "not_point":
            rows.append(ScoreInput(clip_id, status="not_point"))
            continue
        if clip.score_status == "multiple_points":
            rows.append(ScoreInput(clip_id, status="multiple_points"))
            opening_slot = False
            continue
        score = clip.confirmed
        if score is None or key is None:
            rows.append(ScoreInput(clip_id, status="point_missing"))
            opening_slot = False
            continue
        assert score.before is not None
        anchor = ConfirmedAnchor(score.before, score.server)
        outcome = predictions[clip_id].outcome if predictions is not None else None
        rows.append(
            ScoreInput(
                clip_id,
                winner_team=score.winner if predictions is None else None,
                winner_side=outcome.winner_side if outcome is not None else None,
                serving_court_side=outcome.server_side if outcome is not None else None,
                anchor=anchor,
                initial=opening_slot and score.before_source == "anchor",
            )
        )
        opening_slot = False
    return tuple(rows)


def score_chains(
    video: ScoredVideo,
    selected: set[str],
    predictions: Mapping[str, Prediction] | None,
) -> dict[AnchorPolicy, ScoreChain]:
    timeline = _timeline(video, selected, predictions)
    return {
        policy: reconstruct_scores(video.match, timeline, policy) for policy in POLICIES
    }


def point_eligibility(video: ScoredVideo) -> dict[str, tuple[bool, bool]]:
    """Return score and outcome eligibility; a repeated point counts once."""
    eligibility = {}
    seen: set[str] = set()
    for clip in video.clips:
        key = clip.match_point_key
        duplicate = key is not None and key in seen
        if key is not None:
            seen.add(key)
        eligibility[clip.annotated_clip.clip_id] = (
            key is not None and not duplicate,
            not duplicate and clip.score_status != "not_point",
        )
    return eligibility


def _ratio(num: float, denom: int) -> float | None:
    return num / denom if denom else None


def _accuracy(pairs: Sequence[tuple[Any, Any]]) -> dict[str, int | float | None]:
    comparable = [(actual, ref) for actual, ref in pairs if ref is not None]
    decided = sum(actual is not None for actual, _ in comparable)
    correct = sum(actual == ref for actual, ref in comparable)
    total = len(comparable)
    return {
        "reference_count": total,
        "decided": decided,
        "correct": correct,
        "wrong": decided - correct,
        "coverage": _ratio(decided, total),
        "accuracy_decided": _ratio(correct, decided),
        "accuracy_all": _ratio(correct, total),
        "false_decision_rate": _ratio(decided - correct, decided),
        "false_decision_rate_all": _ratio(decided - correct, total),
    }


def _confusion(
    pairs: Sequence[tuple[Any, Any]], label: Any
) -> dict[str, int | float | None]:
    tp = sum(pred == label and ref == label for pred, ref in pairs)
    fp = sum(pred == label and ref != label for pred, ref in pairs)
    fn = sum(pred != label and ref == label for pred, ref in pairs)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def _streaks(flags: Sequence[bool]) -> list[int]:
    lengths = []
    length = 0
    for flag in (*flags, False):
        if flag:
            length += 1
        elif length:
            lengths.append(length)
            length = 0
    return lengths


def _scoring_stats(
    rows: Sequence[dict[str, Any]], chain: ScoreChain, clip_ids: set[str]
) -> dict[str, Any]:
    canonical = [row for row in rows if row["score_eligible"]]
    flags: list[bool] = []
    wrong_known: list[bool] = []
    states = {state.clip_id: state for state in chain.states}
    pairs = [
        (row["reference"], states[row["clip_id"]])
        for row in canonical
        if row["clip_id"] in clip_ids
    ]
    for row in rows:
        state = states[row["clip_id"]]
        if state.hold_reason in ("not_point", "duplicate"):
            continue
        expected = row["reference"].get("after")
        eligible = row["clip_id"] in clip_ids and row["score_eligible"]
        error = eligible and (
            state.after is None or count_to_dict(state.after) != expected
        )
        flags.append(error)
        wrong_known.append(error and state.after is not None)
    before = [
        (count_to_dict(state.before) if state.before else None, ref["before"])
        for ref, state in pairs
    ]
    after = [
        (count_to_dict(state.after) if state.after else None, ref["after"])
        for ref, state in pairs
    ]
    restart = [
        (count_to_dict(state.after) if state.after else None, ref["after"])
        for ref, state in pairs
        if state.anchor_recovery_attempt
    ]
    holds = Counter(
        state.hold_reason for _, state in pairs if state.hold_reason is not None
    )
    return {
        "point_count": len(pairs),
        "winner_team": _accuracy(
            [(state.winner_team, ref["winner_team"]) for ref, state in pairs]
        ),
        "server": _accuracy([(state.server, ref["server"]) for ref, state in pairs]),
        "before_score": _accuracy(before),
        "after_score": _accuracy(after),
        "game_boundary": _confusion(
            [(state.game_ended, ref["game_ended"]) for ref, state in pairs], True
        ),
        "match_boundary": _confusion(
            [(state.match_ended, ref["match_ended"]) for ref, state in pairs], True
        ),
        "non_exact_after_streak_lengths": _streaks(flags),
        "wrong_emitted_after_streak_lengths": _streaks(wrong_known),
        "anchor_recovery_count": len(restart),
        "anchor_recovery_rate": _ratio(
            sum(pred == ref for pred, ref in restart), len(restart)
        ),
        "unknown_count": sum(holds.values()),
        "unknown_rate": _ratio(sum(holds.values()), len(pairs)),
        "hold_reasons": dict(holds),
    }


def _reference_side(clip: ScoredClip) -> CourtEnd | None:
    sides = {
        event.court_side
        for event in clip.annotated_clip.events
        if event.in_point
        and event.status == "certain"
        and event.subtype in SERVE_SUBTYPES
    }
    side = next(iter(sides)) if len(sides) == 1 else None
    if side is None or clip.confirmed is None:
        return None
    return court_side(side if clip.confirmed.server == clip.confirmed.winner else -side)


def _reference(
    video: ScoredVideo, clip: ScoredClip, gt: GroundTruth | None
) -> dict[str, Any]:
    score, after = clip.confirmed, clip.score_after
    before = score.before if score is not None else None
    terminal = gt.points[clip.annotated_clip.clip_id] if gt is not None else None
    return {
        "score_source": "projects_json" if score is not None else None,
        "before": count_to_dict(before) if before else None,
        "after": count_to_dict(after) if after else None,
        "winner_team": score.winner if score is not None else None,
        "winner_side": terminal.winner_side
        if terminal is not None
        else _reference_side(clip),
        "winner_side_source": "terminal_gt"
        if terminal is not None
        else "projects_json+oracle_serve_side",
        "server": score.server if score is not None else None,
        "game_ended": (before.games, before.sets) != (after.games, after.sets)
        if before and after
        else None,
        "match_ended": match_over(video.match.rules, after) if after else None,
        "terminal_gt": asdict(terminal) if terminal is not None else None,
    }


def _absolute_quantiles(errors: Sequence[float]) -> dict[str, float | None]:
    if not errors:
        return {"median": None, "p90": None, "max": None}
    absolute = np.abs(np.asarray(errors))
    return {
        "median": float(np.median(absolute)),
        "p90": float(np.percentile(absolute, 90)),
        "max": float(absolute.max()),
    }


def outcome_statistics(
    points: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Score winner, terminal cause and time against the evaluation references."""
    labeled = [(p, r["terminal_gt"]) for p, r in points if r["terminal_gt"] is not None]
    causes = [
        (p["terminal_cause"], gt["terminal_cause"])
        for p, gt in labeled
        if gt["terminal_cause"] != "unknown"
    ]
    by_label = {
        cause: _confusion(causes, cause)
        for cause in get_args(TerminalCause)
        if cause != "unknown"
    }
    supported_f1 = [
        f1
        for score in by_label.values()
        if score["support"] and (f1 := score["f1"]) is not None
    ]
    timed = [(p, gt) for p, gt in labeled if gt["terminal_time_s"] is not None]
    paired_seconds = [
        p["terminal_time_s"] - gt["terminal_time_s"]
        for p, gt in timed
        if p["terminal_time_s"] is not None
    ]
    paired_frames = [
        p["terminal_frame"] - gt["terminal_frame"]
        for p, gt in timed
        if p["terminal_frame"] is not None and gt["terminal_frame"] is not None
    ]
    decided = sum(p["winner_side"] is not None for p, _ in points)
    return {
        "point_count": len(points),
        "decided_count": decided,
        "coverage": _ratio(decided, len(points)),
        "winner_side": _accuracy(
            [(p["winner_side"], r["winner_side"]) for p, r in points]
        ),
        "cause": _accuracy([(p if p != "unknown" else None, r) for p, r in causes]),
        "cause_by_label": by_label,
        "cause_macro_f1": _ratio(sum(supported_f1), len(supported_f1)),
        "unknown_gt_cause_count": len(labeled) - len(causes),
        "terminal_time": {
            "reference_count": len(timed),
            "missing_reference_count": len(labeled) - len(timed),
            "paired_count": len(paired_seconds),
            "paired_frame_count": len(paired_frames),
            "mae_s": _ratio(
                sum(abs(error) for error in paired_seconds), len(paired_seconds)
            ),
            "signed_mean_s": _ratio(sum(paired_seconds), len(paired_seconds)),
            "absolute_error_s": _absolute_quantiles(paired_seconds),
            "absolute_error_frames": _absolute_quantiles(paired_frames),
        },
        "hold_reasons": dict(
            Counter(p["hold_reason"] for p, _ in points if p["hold_reason"] is not None)
        ),
        "cause_hold_reasons": dict(
            Counter(
                p["cause_hold_reason"]
                for p, _ in points
                if p["cause_hold_reason"] is not None
            )
        ),
    }


def _score_record(state: ScoreState) -> dict[str, Any]:
    record = asdict(state)
    del record["clip_id"]
    record["before"] = count_to_dict(state.before) if state.before else None
    record["after"] = count_to_dict(state.after) if state.after else None
    return record


def evaluate(
    video: ScoredVideo,
    predictions: Mapping[InputMode, Mapping[str, Prediction]],
    splits: Sequence[str],
    gt: GroundTruth | None,
) -> dict[str, Any]:
    selected = {clip.annotated_clip.clip_id for clip in video.clips if clip.annotated_clip.split in splits}
    if (
        not selected
        or not predictions
        or any(by_clip.keys() != selected for by_clip in predictions.values())
    ):
        raise ValueError("Predictions must cover the selected evaluation inventory")
    timelines = {
        "A": score_chains(video, selected, None),
        **{
            f"B/{mode}": score_chains(video, selected, by_clip)
            for mode, by_clip in predictions.items()
        },
    }
    by_chain = {
        scenario: {
            policy: {state.clip_id: state for state in chain.states}
            for policy, chain in policies.items()
        }
        for scenario, policies in timelines.items()
    }
    rows: list[dict[str, Any]] = []
    eligibility = point_eligibility(video)
    for clip in video.clips:
        clip_id = clip.annotated_clip.clip_id
        key = clip.match_point_key
        score_eligible, outcome_eligible = eligibility[clip_id]
        available = clip_id in selected
        reference = _reference(video, clip, gt) if available else {}
        point_outcomes = (
            {
                mode: asdict(by_clip[clip_id].outcome)
                for mode, by_clip in predictions.items()
            }
            if available
            else {}
        )
        error_types: dict[str, list[str]] = {}
        for mode, prediction in point_outcomes.items():
            errors = []
            if prediction["hold_reason"]:
                errors.append(prediction["hold_reason"])
            elif (
                reference["winner_side"] is not None
                and prediction["winner_side"] != reference["winner_side"]
            ):
                errors.append("wrong_winner_side")
            if prediction["cause_hold_reason"]:
                errors.append(prediction["cause_hold_reason"])
            if reference["terminal_gt"] and reference["terminal_gt"][
                "terminal_cause"
            ] not in ("unknown", prediction["terminal_cause"]):
                errors.append(
                    "cause_abstention"
                    if prediction["terminal_cause"] == "unknown"
                    else "wrong_terminal_cause"
                )
            error_types[mode] = errors
        rows.append(
            {
                "clip_id": clip_id,
                "split": clip.annotated_clip.split,
                "point_key": POINT_KEY,
                "match_point_key": key,
                "score_eligible": score_eligible,
                "outcome_eligible": outcome_eligible,
                "reference": reference,
                "predictions": point_outcomes,
                "error_types": error_types,
                "scores": {
                    scenario: {
                        policy: _score_record(states[clip_id])
                        for policy, states in policies.items()
                    }
                    for scenario, policies in by_chain.items()
                }
                if available
                else {},
            }
        )

    def report(ids: set[str]) -> dict[str, Any]:
        group = [
            row for row in rows if row["clip_id"] in ids and row["outcome_eligible"]
        ]
        def point_outcomes(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
            return {
                mode: outcome_statistics(
                    [(row["predictions"][mode], row["reference"]) for row in rows]
                )
                for mode in predictions
            }

        result = {
            "point_outcome": point_outcomes(group),
            "score_chain": {
                scenario: {
                    policy: _scoring_stats(rows, chain, ids)
                    for policy, chain in policies.items()
                }
                for scenario, policies in timelines.items()
            },
        }
        if gt is not None:
            high = [
                row
                for row in group
                if row["reference"]["terminal_gt"]["confidence"] == "high"
            ]
            result["point_outcome_high_confidence"] = point_outcomes(high)
        return result

    return {
        "metrics": {
            "overall": report(selected),
            **{
                split: report({row["clip_id"] for row in rows if row["split"] == split})
                for split in splits
            },
        },
        "chain_match_complete": {
            scenario: {
                policy: chain.match_complete for policy, chain in policies.items()
            }
            for scenario, policies in timelines.items()
        },
        "rows": [row for row in rows if row["clip_id"] in selected],
        "estimated_scores": {mode: timelines[f"B/{mode}"] for mode in predictions},
    }
