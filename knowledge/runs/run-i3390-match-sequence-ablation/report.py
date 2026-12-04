"""Paired comparison and diagnostic connections for the Meiji ablation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from statistics import median
from typing import Any

from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    MatchInput,
    SequenceState,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    DiagnosticArc,
    JointGraph,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import Reachability

FACT_STATUS = ("correct_facts", "included_facts", "wrong_facts")


def diagnostic_connections(
    graph: JointGraph,
    support: Reachability,
    observed: MatchInput,
    included: set[str],
) -> list[dict[str, Any]]:
    """Witness every changed join on minimum-rejection paths, across skips too."""
    if graph.relaxed_constraint is None:
        return []
    clip_ids = [
        clip.clip_id
        for (start, stop), clip in zip(graph.window_layers, observed.clips, strict=True)
        for _ in range(start, stop)
    ]
    arrivals: list[dict[int, set[SequenceState]]] = [
        defaultdict(set) for _ in support.connected
    ]
    rows = []
    for start, layer in enumerate(support.connected):
        if not layer:
            continue
        clip_id = clip_ids[start]
        witnessed: set[tuple[int, SequenceState, SequenceState]] = set()
        for arc in layer:
            previous = arrivals[start].get(arc.before, set())
            following = arrivals[arc.stop][arc.after]
            if isinstance(arc, DiagnosticArc):
                before = graph.states[arc.score_before]
                following.add(graph.states[arc.score_after])
                if clip_id in included:
                    witnessed.update(
                        (arc.choice, after, before)
                        for after in previous
                        if after != before
                    )
            else:
                following.update(previous)
        for choice, previous, following in sorted(witnessed, key=repr):
            rows.append(
                {
                    "clip_id": clip_id,
                    "start_frame": graph.choices[choice].start_frame,
                    "constraint": graph.relaxed_constraint,
                    "previous_move_after": asdict(previous),
                    "next_move_before": asdict(following),
                }
            )
    return rows


def paired_change(
    previous: dict[str, Any],
    current: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    old_rows = [row for row in previous["rows"] if split in ("overall", row["split"])]
    new_rows = [row for row in current["rows"] if split in ("overall", row["split"])]
    recovered, lost_correct, lost_inclusion, added_wrong = [], [], [], []
    ratios = []
    for old, new in zip(old_rows, new_rows, strict=True):
        clip = old["clip_id"]
        if clip != new["clip_id"]:
            raise ValueError(f"{split}: conditions disagree on reference clip order")
        correct = set(new["correct_facts"])
        old_correct = set(old["correct_facts"])
        new_wrong = set(new["wrong_facts"])
        old_wrong = set(old["wrong_facts"])
        focus = {"winner_side", "score_after"}
        if new["reference_game_end"]:
            focus.add("game_boundary")
        gains = (correct - old_correct) & focus
        fixed = old_wrong - new_wrong
        if gains or fixed:
            recovered.append(
                {
                    "clip_id": clip,
                    "newly_correct": sorted(gains),
                    "resolved_wrong": sorted(fixed),
                }
            )
        for losses, names in (
            (lost_correct, old_correct - correct),
            (lost_inclusion, set(old["included_facts"]) - set(new["included_facts"])),
            (added_wrong, new_wrong - old_wrong),
        ):
            if names:
                losses.append({"clip_id": clip, "facts": sorted(names)})
        if old["score_after_included"] and new["score_after_included"]:
            ratios.append(new["score_after_candidates"] / old["score_after_candidates"])

    group = current["groups"][split]
    wrong = sum(
        metric["wrong"]
        for section in ("facts", "serve_attempts")
        for metric in group[section].values()
    )
    ratio = median(ratios) if ratios else None
    return {
        "recovered": recovered,
        "lost_correct": lost_correct,
        "lost_inclusion": lost_inclusion,
        "added_wrong": added_wrong,
        "wrong": wrong,
        "stops": group["ledger"]["stopped"],
        "safe": not (
            wrong or group["ledger"]["stopped"] or lost_correct or lost_inclusion
        ),
        "median_candidate_ratio": ratio,
        "paired_candidates": len(ratios),
        "narrows_candidates": ratio is not None and ratio <= 0.8,
    }


def summarize(reports: dict[str, dict[str, Any]], final: bool) -> dict[str, Any]:
    splits = (
        ("train", "val", "test", "overall") if final else ("train", "val", "overall")
    )
    comparisons = {}
    for old, new, kind in (
        ("ball", "roots-auto", "input"),
        ("roots-auto", "wrists-auto", "input"),
        ("roots-auto", "roots-gt", "identity"),
        ("wrists-auto", "wrists-gt", "identity"),
        ("wrists-auto", "without-service-order", "constraint"),
        ("wrists-auto", "without-end-changes", "constraint"),
        ("wrists-auto", "without-game-boundary", "constraint"),
        ("wrists-auto", "coarse-events", "event_labels"),
    ):
        changes = {
            split: paired_change(
                reports[old]["connected"], reports[new]["connected"], split
            )
            for split in splits
        }
        comparison = {"previous": old, "current": new, "kind": kind, "splits": changes}
        if kind == "input":
            train, val = changes["train"], changes["val"]
            supported = bool(
                train["safe"]
                and val["safe"]
                and val["recovered"]
                and len(train["recovered"]) + len(val["recovered"]) >= 2
            )
            comparison["passes_development"] = supported
            if final:
                comparison["required_by_preregistered_criteria"] = bool(
                    supported
                    and changes["test"]["safe"]
                    and changes["test"]["recovered"]
                )
        comparisons[new] = comparison
    return comparisons
