"""Project candidate paths and evaluate them with C15's reference conventions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable
from dataclasses import asdict, replace
from math import log
from statistics import median
from typing import TYPE_CHECKING, Any

from src.tennis_scene.analytics.ingest.v4_reader import SPLITS
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    Fact,
    ReferencePoint,
    References,
    SourceWindow,
    _edge_projection,
    _precision_recall,
    check_source_windows,
    fact_metrics,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import JointGraph
from src.tennis_scene.analytics.point_outcome.sequence.lattice import Arc, WeightedPaths
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    match_serves,
)
from src.utils.tennis_scoring import ScoreCount

if TYPE_CHECKING:
    from src.tennis_scene.analytics.point_outcome.sequence.confirmation_radius import (
        RadiusAudit,
        WindowRadii,
    )
    from src.tennis_scene.analytics.point_outcome.sequence.observation_conflicts import (
        ConflictAudit,
        WindowConflicts,
    )

Layers = tuple[tuple[Arc, ...], ...]
ATTEMPT_FIELDS = ("number", "replay_index", "result", "fault_cause", "server_side")
RADIUS_HOLD = "low_confirmation_radius"
OBSERVATION_CONFLICT_HOLD = "observation_sources_disagree"


def _fact(
    expected: Hashable | None,
    values: Iterable[Hashable | None],
    *,
    same_point: bool,
) -> Fact:
    values = frozenset(values)
    return Fact(expected, values - {None}, same_point and None not in values)


def _covering(graph: JointGraph, arcs: Iterable[Arc], frame: int | None) -> list[Arc]:
    if frame is None:
        return []
    return [
        arc
        for arc in arcs
        if graph.choices[arc.choice].start_frame
        <= frame
        < graph.choices[arc.choice].stop_frame
    ]


def _projection(graph: JointGraph, arc: Arc) -> dict[str, Hashable | None]:
    choice = graph.choices[arc.choice]
    point = choice.point
    if point is None:
        return {}
    edge = graph.score_edge(arc)
    before = edge.before.match
    context = graph.point_context(arc)
    assert context is not None
    end = before.end_for(edge.winner)
    agrees = point.outcome.winner_side in (None, end)
    return {
        "point_start": _start_frame(graph, arc),
        "point_end": point.outcome.terminal_frame if agrees else None,
        "server_side": context.court_end if point.serves else None,
        "service_court": context.service_court if point.serves else None,
        "winner_side": end if not choice.latent else None,
        "terminal_cause": point.outcome.terminal_cause
        if agrees and point.outcome.terminal_cause != "unknown"
        else None,
        "winner_team": edge.winner,
        "server_team": edge.server,
        "score_before": before.count,
        "score_after": edge.after.match.count,
        "games_before": before.count.games,
        "games_after": edge.after.match.count.games,
        "game_boundary": edge.game_ended,
        "scored_transition": _edge_projection(edge),
    }


def _point_opening(graph: JointGraph, arc: Arc) -> tuple[int, str] | None:
    """Identify a point candidate by its first observed serve."""
    point = graph.choices[arc.choice].point
    if point is None or not point.serves:
        return None
    serve = point.serves[0]
    return serve.frame, serve.attempt.source_event_id


def _same_point(graph: JointGraph, arcs: Iterable[Arc]) -> bool:
    openings = {_point_opening(graph, arc) for arc in arcs}
    return len(openings) == 1 and None not in openings


def _owns_point(graph: JointGraph, arc: Arc, source: SourceWindow | None) -> bool:
    if source is None:
        return True
    opening = _point_opening(graph, arc)
    frame = graph.choices[arc.choice].start_frame if opening is None else opening[0]
    return bool(source.contains(frame))


def _point_facts(
    graph: JointGraph,
    arcs: list[Arc],
    expected: dict[str, Hashable | None],
    source: SourceWindow | None = None,
) -> dict[str, Fact]:
    values: dict[str, set[Hashable | None]] = {name: set() for name in expected}
    for arc in arcs:
        projection = _projection(graph, arc) if _owns_point(graph, arc, source) else {}
        for name, field in values.items():
            field.add(projection.get(name))
    same_point = _same_point(graph, arcs)
    return {
        name: _fact(value, values[name], same_point=same_point)
        for name, value in expected.items()
    }


def _counts_bounds(values: Iterable[Hashable]) -> dict[str, list[int]] | None:
    counts = [value for value in values if isinstance(value, ScoreCount)]
    if not counts:
        return None
    result = {}
    for attr in ("points", "games", "sets"):
        pairs = [pair for count in counts if (pair := getattr(count, attr)) is not None]
        if pairs:
            result[attr] = [
                min(pair[0] for pair in pairs),
                max(pair[0] for pair in pairs),
                min(pair[1] for pair in pairs),
                max(pair[1] for pair in pairs),
            ]
    return result


def score_candidates(
    graph: JointGraph,
    layers: Layers,
    window: int,
    frame: int,
) -> dict[str, Any]:
    """Get an observation-time projection without any reference data."""
    if graph.relaxed_constraint is not None:
        raise ValueError("Relaxed connections are for diagnostic scoring only")
    first, stop = graph.window_layers[window]
    arcs = _covering(graph, (arc for row in layers[first:stop] for arc in row), frame)
    fields = ("score_before", "score_after", "winner_team", "game_boundary")
    facts = _point_facts(graph, arcs, dict.fromkeys(fields))
    same_point = _same_point(graph, arcs)
    held = set()
    if graph.confirmation_radii is not None:
        held = graph.confirmation_radii.windows[window].guard(facts, frame)
    conflicts = {}
    if graph.observation_conflicts is not None:
        conflicts = graph.observation_conflicts[window].guard(facts, frame)
    return {
        name: {
            "candidates": fact.candidates,
            "confirmed": fact.confirmed,
            "bounds": _counts_bounds(fact.candidates),
            "hold": (
                None
                if fact.confirmed
                else RADIUS_HOLD
                if name in held
                else OBSERVATION_CONFLICT_HOLD
                if name in conflicts
                else "point_correspondence_unresolved"
                if not same_point
                else "point_or_value_unobserved"
                if not fact.complete
                else "multiple_candidates"
            ),
        }
        for name, fact in facts.items()
    }


def observation_arcs(
    graph: JointGraph, arcs: Iterable[Arc], frame: int
) -> list[Arc]:
    return _covering(graph, arcs, frame)


def observed_opening(graph: JointGraph, arc: Arc) -> tuple[int, str] | None:
    return _point_opening(graph, arc)


def arc_projection(graph: JointGraph, arc: Arc) -> dict[str, Hashable | None]:
    return _projection(graph, arc)


def count_bounds(values: Iterable[Hashable]) -> dict[str, list[int]] | None:
    return _counts_bounds(values)


def _start_frame(graph: JointGraph, arc: Arc) -> int | None:
    point = graph.choices[arc.choice].point
    if point is None or not point.serves:
        return None
    first = point.serves[0]
    outcome = point.outcome
    if outcome.hold_reason in ("point_start_unresolved", "serve_not_observed"):
        return None
    # The local rules check a contact's side before checking whether it is a serve.
    if (
        outcome.hold_reason == "contact_side_unknown"
        and not outcome.serve_attempts
        and outcome.evidence_event_ids
        and outcome.evidence_event_ids[0] != first.attempt.source_event_id
    ):
        return None
    frame: int = first.frame
    return frame


def _attempt_values(
    graph: JointGraph, arc: Arc, event_id: str
) -> tuple[Hashable | None, ...] | None:
    point = graph.choices[arc.choice].point
    if point is None:
        return None
    for serve in point.serves:
        attempt = serve.attempt
        if attempt.source_event_id == event_id:
            context = graph.point_context(arc)
            return (
                attempt.serve_number,
                attempt.replay_index,
                None if attempt.result == "unknown" else attempt.result,
                attempt.fault_cause,
                context.court_end if context is not None else None,
            )
    return None


def _attempt_projections(
    graph: JointGraph,
    arcs: list[Arc],
    ref: ReferencePoint,
    window: int,
    source: SourceWindow | None = None,
    *,
    radii: WindowRadii | None = None,
    audit: dict[str, RadiusAudit] | None = None,
    radius_holds: set[str] | None = None,
    conflicts: WindowConflicts | None = None,
    conflict_audit: dict[str, ConflictAudit] | None = None,
) -> tuple[list[dict[str, Fact]], int, int]:
    frames: dict[int, str] = {}
    for choice in {arc.choice for arc in arcs}:
        point = graph.choices[choice].point
        if point is not None:
            frames.update(
                {
                    serve.frame: serve.attempt.source_event_id
                    for serve in point.serves
                    if source is None or source.contains(serve.frame)
                }
            )
    attempts = {}
    for frame, event_id in sorted(frames.items()):
        values: dict[str, set[Hashable | None]] = {
            field: set() for field in ATTEMPT_FIELDS
        }
        at_attempt = _covering(graph, arcs, frame)
        observations = [_attempt_values(graph, arc, event_id) for arc in at_attempt]
        if observations and all(item is not None for item in observations):
            for data in observations:
                assert data is not None
                for field, value in zip(ATTEMPT_FIELDS, data, strict=True):
                    values[field].add(value)
            attempts[frame] = values, _same_point(graph, at_attempt), event_id
    ordered = tuple(attempts)
    matching = match_serves(
        [attempt.frame for attempt in ref.attempts], ordered, window
    )
    facts = []
    for index, attempt in enumerate(ref.attempts):
        expected = (
            attempt.number,
            attempt.replay,
            attempt.result,
            attempt.fault,
            attempt.end,
        )
        matched_frame = ordered[matching[index]] if index in matching else None
        candidates, same_point, matched_event = (
            attempts[matched_frame] if matched_frame is not None else ({}, False, None)
        )
        row = {
            field: _fact(value, candidates.get(field, ()), same_point=same_point)
            for field, value in zip(ATTEMPT_FIELDS, expected, strict=True)
        }
        if radii is not None and matched_frame is not None:
            attempt_audit: dict[str, RadiusAudit] | None = {} if audit is not None else None
            held = radii.guard(
                row, matched_frame, event_id=matched_event, audit=attempt_audit
            )
            if radius_holds is not None:
                radius_holds.update(f"attempt[{index}].{field}" for field in held)
            if audit is not None and attempt_audit is not None:
                audit.update(
                    (f"attempt[{index}].{field}", item)
                    for field, item in attempt_audit.items()
                )
        if conflicts is not None and conflict_audit is not None:
            conflict_audit.update(
                (f"attempt[{index}].{field}", item)
                for field, item in conflicts.guard(
                    row, matched_frame, event_id=matched_event
                ).items()
            )
        facts.append(row)
    return facts, len(matching), len(ordered)


def _expected(ref: ReferencePoint) -> dict[str, Hashable | None]:
    return {
        "point_start": ref.start_frame,
        "point_end": ref.terminal_frame,
        "server_side": ref.server_side,
        "service_court": ref.service_court,
        "winner_side": ref.winner_side,
        "terminal_cause": ref.terminal_cause,
        "winner_team": ref.winner,
        "server_team": ref.server,
        "score_before": ref.before,
        "score_after": ref.after,
        "games_before": ref.before.games if ref.before is not None else None,
        "games_after": ref.after.games if ref.after is not None else None,
        "game_boundary": ref.game_ended,
        "scored_transition": ref.projection(),
    }


def _boundary_fact(expected: int | None, frame: Fact, window: int) -> Fact:
    return _fact(
        True if expected is not None else None,
        (
            abs(value - expected) <= window
            if isinstance(value, int) and expected is not None
            else None
            for value in frame.candidates
        ),
        same_point=frame.confirmed,
    )


def _reference_frame(ref: ReferencePoint) -> int | None:
    frame: int | None = (
        ref.start_frame if ref.start_frame is not None else ref.terminal_frame
    )
    return frame


def _row(
    graph: JointGraph,
    support: Layers,
    rules: Layers | None,
    index: int,
    ref: ReferencePoint,
    fps: float,
    source: SourceWindow | None = None,
    *,
    include_confirmation_radii: bool = False,
) -> dict[str, Any]:
    first, stop = graph.window_layers[index]
    arcs = [arc for layer in support[first:stop] for arc in layer]
    frame = _reference_frame(ref)
    matching = _covering(graph, arcs, frame)
    expected = _expected(ref)
    window = round(SERVE_MATCH_WINDOW_S * fps)
    facts = _point_facts(graph, matching, expected, source)
    radii = (
        None if graph.confirmation_radii is None else graph.confirmation_radii.windows[index]
    )
    radius_audit: dict[str, RadiusAudit] | None = {} if include_confirmation_radii else None
    radius_holds = set() if radii is None else radii.guard(facts, frame, audit=radius_audit)
    conflicts = (
        None if graph.observation_conflicts is None else graph.observation_conflicts[index]
    )
    conflict_audit = {} if conflicts is None else conflicts.guard(facts, frame)
    opening = facts["point_start"]
    for name, expected_frame in (
        ("point_start", ref.start_frame),
        ("point_end", ref.terminal_frame),
    ):
        field = f"{name}_within_window"
        facts[field] = _boundary_fact(
            expected_frame, facts.pop(name), window
        )
        if radius_audit is not None and name in radius_audit:
            item = radius_audit.pop(name)
            assert isinstance(item.value, int)
            radius_audit[field] = replace(
                item,
                correct=None if expected_frame is None else abs(item.value - expected_frame) <= window,
            )
    attempt_facts, matched_attempts, emitted_attempts = _attempt_projections(
        graph, arcs, ref, window, source, radii=radii, audit=radius_audit,
        radius_holds=radius_holds, conflicts=conflicts, conflict_audit=conflict_audit,
    )

    starts = {
        start
        for arc in arcs
        if (start := _start_frame(graph, arc)) is not None
        and (source is None or source.contains(start))
    }
    point_openings = set()
    game_ends = set()
    for start in starts:
        at_opening = _covering(graph, arcs, start)
        if (
            _same_point(graph, at_opening)
            and all(_start_frame(graph, arc) == start for arc in at_opening)
        ):
            if radii is not None and radii.defers(start, "point_start"):
                continue
            point_openings.add(start)
            if (
                all(graph.score_edge(arc).game_ended for arc in at_opening)
                and (radii is None or not radii.defers(start, "game_boundary"))
                and (conflicts is None or "game_boundary" not in conflicts.at_frame(start))
            ):
                game_ends.add(start)
    matched_start = next(iter(opening.candidates)) if opening.confirmed else None
    rules_after = set() if rules is None else {
        graph.score_after(arc).match.count
        for arc in _covering(
            graph, (arc for row in rules[first:stop] for arc in row), frame
        )
        if graph.choices[arc.choice].point is not None
        and _owns_point(graph, arc, source)
    }
    after = facts["score_after"]
    causes = {
        choice.reason
        for arc in arcs
        if (choice := graph.choices[arc.choice]).reason is not None
    }
    if radius_holds:
        causes.add(RADIUS_HOLD)
    if conflict_audit:
        causes.add(OBSERVATION_CONFLICT_HOLD)
    return {
        "clip_id": ref.clip_id,
        "split": ref.split,
        "facts": facts,
        "attempts": attempt_facts,
        "matched_attempts": matched_attempts,
        "predicted_attempts": emitted_attempts,
        "reference_attempts": sum(
            attempt.frame is not None for attempt in ref.attempts
        ),
        "predicted_points": len(point_openings),
        "candidate_point_openings": len(starts),
        "matched_point": matched_start in point_openings,
        "reference_point": _reference_frame(ref) is not None,
        "predicted_game_ends": len(game_ends),
        "matched_game_end": matched_start in game_ends and ref.game_ended is True,
        "reference_game_end": ref.game_ended is True,
        "connected_score_edges": sum(
            graph.choices[arc.choice].point is not None
            and _owns_point(graph, arc, source)
            for arc in arcs
        ),
        "score_after_candidates": len(after.candidates),
        "rule_only_score_after_candidates": len(rules_after),
        "score_after_ratio": len(after.candidates) / len(rules_after)
        if rules_after
        else None,
        "score_after_included": ref.after in after.candidates,
        "score_after_unique": after.confirmed,
        "score_after_bounds": _counts_bounds(after.candidates),
        "scored_transition_candidates": len(facts["scored_transition"].candidates),
        "scored_transition_included": ref.projection()
        in facts["scored_transition"].candidates,
        "winner_side_correct": facts["winner_side"].confirmed
        and facts["winner_side"].candidates == {ref.winner_side},
        "winner_side_held": not facts["winner_side"].confirmed,
        "holds": sorted(
            causes
            if _same_point(graph, matching)
            else causes | {"point_correspondence_unresolved"}
        ),
        "reference_provenance": ref.provenance,
        "reference_confidence": ref.confidence,
        **({"confirmation_radii": radius_audit} if radius_audit is not None else {}),
        **({"observation_conflicts": conflict_audit} if conflicts is not None else {}),
    }


def _whole_path(
    graph: JointGraph,
    layers: Layers,
    refs: tuple[ReferencePoint, ...],
    source_windows: tuple[SourceWindow, ...] | None = None,
    *,
    splits: frozenset[str] | None = None,
) -> bool:
    per_window: list[list[tuple[ReferencePoint, SourceWindow | None]]] = [
        [] for _ in graph.window_layers
    ]
    for index, ref in enumerate(refs):
        if splits is not None and ref.split not in splits:
            continue
        source = None if source_windows is None else source_windows[index]
        per_window[index if source is None else source.window].append(
            (ref if source is None else source.shift_reference(ref), source)
        )
    states = set(graph.lattice.initial)
    for (first, stop), window in zip(graph.window_layers, per_window, strict=True):
        targets = [
            (ref.projection(), _reference_frame(ref), source) for ref, source in window
        ]
        reached: dict[int, set[tuple[int, int]]] = {
            first: {(state, 0) for state in states}
        }
        for start in range(first, stop):
            current = reached.get(start, set())
            for arc in layers[start]:
                choice = graph.choices[arc.choice]
                following = reached.setdefault(arc.stop, set())
                for matched in range(len(targets) + 1):
                    if (arc.before, matched) not in current:
                        continue
                    if choice.point is None or (splits is not None and not targets):
                        following.add((arc.after, matched))
                    elif matched < len(targets):
                        target, frame, source = targets[matched]
                        if (
                            frame is not None
                            and choice.start_frame <= frame < choice.stop_frame
                            and _owns_point(graph, arc, source)
                            and _edge_projection(graph.score_edge(arc)) == target
                        ):
                            following.add((arc.after, matched + 1))
        states = {
            state
            for state, matched in reached.get(stop, set())
            if matched == len(targets)
        }
        if not states:
            return False
    return True


def _groups(rows: list[dict[str, Any]], stops: dict[str, set[str]]) -> dict[str, Any]:
    attempts = [attempt for row in rows for attempt in row["attempts"]]
    ratios = [
        row["score_after_ratio"]
        for row in rows
        if row["score_after_candidates"] and row["score_after_ratio"] is not None
    ]
    clips = {row["clip_id"] for row in rows}
    stopped, eligible, resumed = (
        len(clips & stops[name]) for name in ("stopped", "eligible", "resumed")
    )
    return {
        "clips": len(rows),
        "facts": {
            name: fact_metrics(row["facts"][name] for row in rows)
            for name in rows[0]["facts"]
        }
        if rows
        else {},
        "serve_attempts": {
            name: fact_metrics(row[name] for row in attempts) for name in attempts[0]
        }
        if attempts
        else {},
        "point_detection": _precision_recall(
            sum(row["matched_point"] for row in rows),
            sum(row["predicted_points"] for row in rows),
            sum(row["reference_point"] for row in rows),
        ),
        "game_boundaries": _precision_recall(
            sum(row["matched_game_end"] for row in rows),
            sum(row["predicted_game_ends"] for row in rows),
            sum(row["reference_game_end"] for row in rows),
        ),
        "serve_detections": _precision_recall(
            sum(row["matched_attempts"] for row in rows),
            sum(row["predicted_attempts"] for row in rows),
            sum(row["reference_attempts"] for row in rows),
        ),
        "high_confidence_terminal_cause": fact_metrics(
            row["facts"]["terminal_cause"]
            for row in rows
            if row["reference_confidence"] == "high"
        ),
        "terminal_cause_by_provenance": {
            str(source): fact_metrics(
                row["facts"]["terminal_cause"]
                for row in rows
                if row["reference_provenance"] == source
            )
            for source in set(row["reference_provenance"] for row in rows)
        },
        "median_score_after_candidate_ratio": median(ratios) if ratios else None,
        "score_after_candidate_ratio_points": len(ratios),
        "ledger": {
            "stopped": stopped,
            "resume_eligible": eligible,
            "restarted": resumed,
            "stop_rate": stopped / len(rows) if rows else None,
            "resume_rate": resumed / eligible if eligible else None,
            "advanced_clips": sum(bool(row["connected_score_edges"]) for row in rows),
            "retained_edges": sum(row["connected_score_edges"] for row in rows),
            "holds": dict(Counter(reason for row in rows for reason in row["holds"])),
        },
    }


def _progress(
    graph: JointGraph,
    layers: Layers,
    observed: MatchInput,
    source_windows: tuple[SourceWindow, ...] | None = None,
) -> dict[str, set[str]]:
    stops: dict[str, set[str]] = {"stopped": set(), "eligible": set(), "resumed": set()}
    waiting = None
    count = len(observed.clips) if source_windows is None else len(source_windows)
    for i in range(count):
        source = None if source_windows is None else source_windows[i]
        index = i if source is None else source.window
        clip_id = observed.clips[index].clip_id if source is None else source.clip_id
        first, stop = graph.window_layers[index]
        advanced = any(
            graph.choices[arc.choice].point is not None
            and _owns_point(graph, arc, source)
            for layer in layers[first:stop]
            for arc in layer
        )
        if advanced and waiting is not None:
            stops["resumed"].add(waiting)
            waiting = None
        if not advanced and waiting is None:
            waiting = clip_id
            stops["stopped"].add(waiting)
            if i + 1 < count:
                stops["eligible"].add(waiting)
    return stops


def evaluate_joint(
    graph: JointGraph,
    layers: Layers,
    rules: Layers | None,
    observed: MatchInput,
    references: References,
    *,
    splits: frozenset[str] | None = None,
    source_windows: tuple[SourceWindow, ...] | None = None,
    include_attempt_errors: bool = False,
    include_fact_status: bool = False,
    include_winner_values: bool = False,
    include_split_paths: bool = False,
    include_confirmation_radii: bool = False,
) -> dict[str, Any]:
    if graph.confirmation_radii is not None and source_windows is not None:
        raise ValueError("Confirmation radii require the original clip correspondence")
    if graph.observation_conflicts is not None and source_windows is not None:
        raise ValueError("Observation conflicts require the original clip correspondence")
    if source_windows is not None:
        check_source_windows(observed, references, source_windows)
    elif tuple(ref.clip_id for ref in references.points) != tuple(
        clip.clip_id for clip in observed.clips
    ):
        raise ValueError("Reference clips must match the observed chronology")
    rows = []
    for i, ref in enumerate(references.points):
        if splits is not None and ref.split not in splits:
            continue
        source = None if source_windows is None else source_windows[i]
        index = i if source is None else source.window
        rows.append(
            _row(
                graph,
                layers,
                rules,
                index,
                ref if source is None else source.shift_reference(ref),
                observed.clips[index].track.fps,
                source,
                include_confirmation_radii=include_confirmation_radii,
            )
        )
    stops = _progress(graph, layers, observed, source_windows)
    groups = {
        split: _groups([row for row in rows if row["split"] == split], stops)
        for split in SPLITS
        if splits is None or split in splits
    }
    groups["overall"] = _groups(rows, stops)
    for row in rows:
        if include_winner_values:
            row["confirmed_winners"] = {
                name: next(iter(fact.candidates)) if fact.confirmed else None
                for name in ("winner_team", "winner_side")
                for fact in (row["facts"][name],)
            }
        if include_fact_status:
            facts = {
                **row["facts"],
                **{
                    f"attempt[{i}].{name}": fact
                    for i, attempt in enumerate(row["attempts"])
                    for name, fact in attempt.items()
                },
            }
            row["correct_facts"] = sorted(
                name
                for name, fact in facts.items()
                if fact.confirmed and fact.expected in fact.candidates
            )
            row["included_facts"] = sorted(
                name for name, fact in facts.items() if fact.expected in fact.candidates
            )
            row["wrong_facts"] = sorted(
                name for name, fact in facts.items() if fact.incorrect
            )
        row["wrong"] = [
            name for name, fact in row.pop("facts").items() if fact.incorrect
        ]
        if include_attempt_errors:
            row["wrong_attempt_rows"] = [
                [i, name]
                for i, attempt in enumerate(row["attempts"])
                for name, fact in attempt.items()
                if fact.incorrect
            ]
        del row["attempts"]
    return {
        "groups": groups,
        "rows": rows,
        **(
            {
                "whole_score_path_included": _whole_path(
                    graph, layers, references.points, source_windows
                )
            }
            if splits is None
            else {}
        ),
        **(
            {
                "score_path_by_split": {
                    split: _whole_path(
                        graph, layers, references.points, source_windows,
                        splits=frozenset((split,)),
                    )
                    for split in groups if split != "overall"
                },
                "requested_score_path_included": (
                    _whole_path(graph, layers, references.points, source_windows, splits=splits)
                ),
            }
            if include_split_paths
            else {}
        ),
    }


def weighted_diagnostics(
    graph: JointGraph,
    layers: Layers,
    weighted: WeightedPaths,
    references: References,
    *,
    splits: frozenset[str],
) -> dict[str, Any]:
    """Measure probability assigned to the correct score and score the best path."""
    path = dict(weighted.best)
    rows: list[dict[str, Any]] = []
    for (first, stop), ref in zip(graph.window_layers, references.points, strict=True):
        if ref.split not in splits:
            continue
        frame = _reference_frame(ref)
        if frame is None:
            continue
        mass = 0.0
        best_score = None
        for start in range(first, stop):
            for arc, weight in zip(
                layers[start], weighted.marginal[start], strict=True
            ):
                choice = graph.choices[arc.choice]
                if (
                    choice.point is None
                    or not choice.start_frame <= frame < choice.stop_frame
                ):
                    continue
                count = graph.score_after(arc).match.count
                if count == ref.after:
                    mass += weight
                if path.get(start) is arc:
                    best_score = count
        rows.append(
            {
                "clip_id": ref.clip_id,
                "split": ref.split,
                "score_after_truth_mass": min(mass, 1.0),
                "viterbi_score_after_correct": best_score is not None
                and best_score == ref.after,
                "viterbi_score_after": asdict(best_score)
                if best_score is not None
                else None,
            }
        )
    return {
        "groups": {
            split: {
                "score_after_mean_negative_log_mass": sum(
                    -log(max(row["score_after_truth_mass"], 1e-12)) for row in selected
                )
                / len(selected)
                if selected
                else None,
                "viterbi_score_after_correct": sum(
                    row["viterbi_score_after_correct"] for row in selected
                ),
                "clips": len(selected),
            }
            for split in sorted(splits)
            for selected in ([row for row in rows if row["split"] == split],)
        },
        "rows": rows,
    }
