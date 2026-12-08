"""Score and compare the fixed whole-match confirmation metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    MatchInput,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    References,
    fact_metrics,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import JointGraph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    Layers,
    evaluate_joint,
)
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import (
    CONDITIONS,
    CONTROL,
    DEGRADED,
    E_CONTROL,
)

ADOPTION_RULE = "match-sequence-confirmation.v1"
METRIC_FIELDS = {"M1": "score_after", "M2": "winner_team", "M3": "terminal_cause"}
MAX_PEAK_RSS_KIB = 2 * 1024**2
MAX_WALL_SECONDS = 120
MAX_M4_DROP = Fraction(5, 100)
Row = dict[str, Any]


def score_match(
    graph: JointGraph,
    layers: Layers,
    observed: MatchInput,
    references: References,
    *,
    splits: frozenset[str] | None,
) -> tuple[Row, list[Row]]:
    """Use the C18 correspondence, confirmation and scoring rules."""
    report = evaluate_joint(
        graph,
        layers,
        None,
        observed,
        references,
        splits=splits,
        include_fact_status=True,
        include_winner_values=True,
        include_split_paths=True,
    )
    groups = {}
    empty = fact_metrics(())
    for split, scores in report["groups"].items():
        facts = scores["facts"]
        after = facts.get("score_after", empty)
        rows = [
            row for row in report["rows"] if split == "overall" or row["split"] == split
        ]
        groups[split] = {
            **{
                key: {
                    "correct": facts.get(field, empty)["correct"],
                    "eligible": facts.get(field, empty)["eligible"],
                    "correct_points": sorted(
                        row["clip_id"] for row in rows if field in row["correct_facts"]
                    ),
                }
                for key, field in METRIC_FIELDS.items()
            },
            "facts": facts,
            "serve_attempts": scores["serve_attempts"],
            "game_boundaries": scores["game_boundaries"],
            "score_after_inclusion": {
                "included": after["included"],
                "eligible": after["eligible"],
            },
            "score_path_included": (
                report["requested_score_path_included"]
                if split == "overall"
                else report["score_path_by_split"][split]
            ),
            "confirmed_winners": {
                field: {
                    row["clip_id"]: value
                    for row in rows
                    if (value := row["confirmed_winners"][field]) is not None
                }
                for field in ("winner_team", "winner_side")
            },
        }
    point_status = [
        {
            key: row[key]
            for key in ("clip_id", "correct_facts", "wrong_facts", "included_facts", "holds")
        }
        for row in report["rows"]
    ]
    return groups, point_status


def winner_retention(control: Mapping[str, Any], degraded: Mapping[str, Any]) -> Row:
    """Count control confirmations that still have the same value for that point."""
    retained = sum(degraded.get(point) == value for point, value in control.items())
    return {
        "retained": retained,
        "control_confirmed": len(control),
        "rate": retained / len(control) if control else None,
    }


def summarize(conditions: Mapping[str, Row], splits: Sequence[str]) -> Row:
    if conditions.keys() != {case.label for case in CONDITIONS}:
        raise ValueError(
            "Evaluation needs both C23 controls and all twelve degraded inputs"
        )
    result = {}
    for split in splits:
        clean = conditions[CONTROL.label]["splits"][split]
        studies = {}
        for case in DEGRADED:
            tested = conditions[case.label]["splits"][split]["confirmed_winners"]
            control = conditions[case.control]["splits"][split]["confirmed_winners"]
            studies[case.label] = {
                **winner_retention(control["winner_team"], tested["winner_team"]),
                "winner_end": winner_retention(
                    control["winner_side"], tested["winner_side"]
                ),
                "control": case.control,
            }
        result[split] = {
            **{name: clean[name] for name in METRIC_FIELDS},
            **({"M3_review_baseline": conditions[CONTROL.label]["M3_review_baseline"][split]}
               if "M3_review_baseline" in conditions[CONTROL.label] else {}),
            "M4": studies,
            "conditions": {
                name: {
                    **({"hold_reason": item["hold_reason"]} if "hold_reason" in item else {}),
                    "wrong": _wrong(item["splits"][split]),
                    "score_after_inclusion": item["splits"][split][
                        "score_after_inclusion"
                    ],
                    "score_path_included": item["splits"][split]["score_path_included"],
                    "resources": item["resources"],
                }
                for name, item in conditions.items()
            },
        }
    return result


def _wrong(group: Row) -> dict[str, int]:
    return {
        f"{section}.{field}": value["wrong"]
        for section in ("facts", "serve_attempts")
        for field, value in group[section].items()
    }


def _retention_rate(row: Row) -> Fraction | None:
    return (
        Fraction(row["retained"], row["control_confirmed"])
        if row["control_confirmed"]
        else None
    )


def _retention_comparison(baseline: Row, candidate: Row) -> Row:
    by_level = {}
    levels = tuple(dict.fromkeys((case.axis, case.strength) for case in DEGRADED))
    for axis, strength in levels:
        cases = [
            case for case in DEGRADED if (case.axis, case.strength) == (axis, strength)
        ]
        pairs = [
            (
                _retention_rate(baseline[case.label]),
                _retention_rate(candidate[case.label]),
            )
            for case in cases
        ]
        deltas = [
            new - old for old, new in pairs if old is not None and new is not None
        ]
        complete = len(deltas) == len(cases)
        mean = sum(deltas, Fraction()) / len(cases) if complete else None
        by_level[f"{axis}-{strength:g}"] = {
            "changes_percentage_points": {
                str(case.seed): float((new - old) * 100)
                if old is not None and new is not None
                else None
                for case, (old, new) in zip(cases, pairs, strict=True)
            },
            "mean_change_percentage_points": float(mean * 100)
            if mean is not None
            else None,
            "improved": complete and all(delta > 0 for delta in deltas),
            "noninferior": mean is not None and mean > -MAX_M4_DROP,
        }
    return {
        "levels": by_level,
        "improved": any(level["improved"] for level in by_level.values()),
        "noninferior": all(level["noninferior"] for level in by_level.values()),
    }


def _safety(baseline: Row, candidate: Row) -> Row:
    base, trial = baseline["conditions"], candidate["conditions"]
    wrong = []
    for case in CONDITIONS:
        current = trial[case.label]["wrong"]
        previous = base[case.label]["wrong"]
        control = trial[case.control]["wrong"]
        for field in sorted(current.keys() | previous.keys() | control.keys()):
            count = current.get(field, 0)
            limit = min(previous.get(field, 0), control.get(field, 0))
            if case in (CONTROL, E_CONTROL):
                limit = 0
            if count > limit:
                wrong.append(
                    {
                        "condition": case.label,
                        "field": field,
                        "count": count,
                        "limit": limit,
                    }
                )
    return {
        "wrong_confirmations": wrong,
        "omitted_scores": [
            name
            for name, item in trial.items()
            if item["score_after_inclusion"]["included"]
            != item["score_after_inclusion"]["eligible"]
        ],
        "disconnected_paths": [
            name for name, item in trial.items() if not item["score_path_included"]
        ],
        "resource_overruns": [
            name
            for name, item in trial.items()
            if item["resources"]["peak_rss_kib"] > MAX_PEAK_RSS_KIB
            or item["resources"]["wall_seconds"] > MAX_WALL_SECONDS
        ],
    }


def compare_reports(baseline: Row, candidate: Row) -> Row:
    """Compare each split and require a score path across all requested splits."""
    if (
        baseline.get("schema_version") != 1
        or candidate.get("schema_version") != 1
        or baseline.get("adoption_rule") != ADOPTION_RULE
        or candidate.get("adoption_rule") != ADOPTION_RULE
        or baseline["inputs"] != candidate["inputs"]
        or baseline["modes"].keys() != set(TERMINAL_MODES)
        or candidate["modes"].keys() != set(TERMINAL_MODES)
    ):
        raise ValueError(
            "Comparison requires the same pinned inputs, rule and both modes"
        )
    splits = baseline["modes"]["unconstrained"]["splits"].keys()
    if any(
        report["modes"][mode]["splits"].keys() != splits
        for report in (baseline, candidate)
        for mode in TERMINAL_MODES
    ):
        raise ValueError("Comparison splits differ")
    disconnected_requested_paths = {}
    for mode in TERMINAL_MODES:
        conditions = candidate["modes"][mode]["conditions"]
        disconnected_requested_paths[mode] = [
            case.label
            for case in CONDITIONS
            if conditions[case.label]["splits"]["overall"]["score_path_included"]
            is not True
        ]
    results = {}
    for split in splits:
        modes = {}
        for mode in TERMINAL_MODES:
            base, trial = (
                report["modes"][mode]["splits"][split]
                for report in (baseline, candidate)
            )
            metrics = {}
            for name in METRIC_FIELDS:
                if base[name]["eligible"] != trial[name]["eligible"]:
                    raise ValueError(
                        f"The reference population differs for {mode}, {split}, {name}"
                    )
                lost = sorted(
                    set(base[name]["correct_points"])
                    - set(trial[name]["correct_points"])
                )
                change = trial[name]["correct"] - base[name]["correct"]
                metrics[name] = {
                    "change": change,
                    "lost_points": lost,
                    "improved": change >= 1,
                    "noninferior": not lost,
                }
            metrics["M4"] = _retention_comparison(base["M4"], trial["M4"])
            safety = _safety(base, trial)
            safety["disconnected_requested_paths"] = disconnected_requested_paths[mode]
            modes[mode] = {
                "metrics": metrics,
                "safety": safety,
                "noninferior": all(
                    item["noninferior"]
                    or (mode == "match_complete" and item["improved"])
                    for item in metrics.values()
                ),
                "improved": any(item["improved"] for item in metrics.values()),
                "passes_safety": not any(safety.values()),
            }
        results[split] = {
            "adopt": modes["match_complete"]["improved"]
            and all(
                item["noninferior"] and item["passes_safety"] for item in modes.values()
            ),
            "modes": modes,
        }
    return {"adoption_rule": ADOPTION_RULE, "splits": results}
