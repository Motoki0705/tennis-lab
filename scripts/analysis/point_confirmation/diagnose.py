"""Per-condition E001 hold inventory, value masks and DP reconciliation."""

from __future__ import annotations

import resource
from collections import Counter
from collections.abc import Collection, Hashable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np

from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    score_match,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    ClipPolicy,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluate_confirmation import (
    _opening_end,
    _research_opening,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    Fact as ScoredFact,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import References
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    JointGraph,
    build_graph,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    Layers,
    _covering,
    _projection,
    _row,
    _same_point,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import reachability
from src.tennis_scene.analytics.point_outcome.sequence.meiji import MeijiObservations
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import (
    CONTROL,
    Condition,
    prepare_condition,
    rebuild_player_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
    project_player_evidence,
)
from src.utils.tennis_scoring import CourtEnd, ScoreCount

from .local_evidence import (
    ITEMS,
    POLICIES,
    Fact,
    LocalSnapshot,
    confirmed_attempts,
    hold_kinds,
    measure_local,
    patch_time_edits,
    with_dropped_frames,
)
from .replay import (
    Distance,
    Mask,
    Reference,
    SearchResult,
    enumerate_worlds,
    make_rows,
    mask_with_replacements,
    reference_rejections,
    validate_reference,
)

TRAIN = frozenset(("train",))
Row = dict[str, Any]


def point_frame(ref: Reference) -> int | None:
    start: int | None = ref.point.start_frame
    return start if start is not None else cast(int | None, ref.point.terminal_frame)


def dp_facts(
    graph: JointGraph,
    layers: Layers,
    index: int,
    frame: int | None,
) -> dict[str, Fact]:
    first, stop = graph.window_layers[index]
    arcs = _covering(graph, (arc for row in layers[first:stop] for arc in row), frame)
    projections = []
    reasons: set[str] = set()
    for arc in arcs:
        option = graph.choices[arc.choice]
        point = option.point
        outcome = _projection(graph, arc)
        if point is not None:
            end = outcome["winner_side"]
            outcome["deciding_shot"] = (
                point.outcome.deciding_contact_event_id
                if point.outcome.winner_side in (None, end)
                else None
            )
            outcome["serve_attempts"] = confirmed_attempts(point.serves)
            reasons.update(
                value
                for value in (
                    point.outcome.hold_reason,
                    point.outcome.cause_hold_reason,
                )
                if value is not None
            )
            reasons.update(
                attempt.hold_reason
                for attempt in point.outcome.serve_attempts
                if attempt.hold_reason
            )
        if option.reason is not None:
            reasons.add(option.reason)
        projections.append(outcome)

    same = _same_point(graph, arcs)
    result = {}
    for name in ITEMS:
        choices = {projection.get(name) for projection in projections}
        if not same:
            reason = "point_correspondence_unresolved"
        elif None in choices:
            reason = "point_or_value_unobserved"
        elif len(choices) != 1:
            reason = "multiple_candidates"
        else:
            result[name] = Fact(next(iter(choices)))
            continue
        result[name] = Fact(None, (reason, *sorted(reasons)))
    return result


def json_value(value: Any) -> Any:
    return asdict(value) if isinstance(value, ScoreCount) else value


def fact_record(facts: dict[str, Fact]) -> Row:
    return {
        name: {"value": json_value(fact.value), "reasons": list(fact.reasons)}
        for name, fact in facts.items()
    }


def scored_fact_record(fact: ScoredFact) -> Row:
    return {
        "expected": json_value(fact.expected),
        "candidates": [
            json_value(value) for value in sorted(fact.candidates, key=repr)
        ],
        "confirmed": fact.confirmed,
        "wrong_confirmation": fact.incorrect,
    }


def audit_point(
    graph: JointGraph,
    layers: Layers,
    index: int,
    ref: Reference,
    fps: float,
) -> Row:
    """Expose the fixed evaluator's facts for a requested train point."""
    row = _row(graph, layers, None, index, ref.point, fps)
    anchor_attempts = ref.value("serve_attempts")
    return {
        "facts": {
            name: scored_fact_record(row["facts"][name])
            for name in ("score_after", "winner_team", "terminal_cause")
        },
        "serve_attempts": [
            {
                "reference_event_id": (
                    anchor_attempts[i][0]
                    if isinstance(anchor_attempts, tuple)
                    else None
                ),
                "reference_frame": attempt.frame,
                "facts": {
                    name: scored_fact_record(fact) for name, fact in facts.items()
                },
            }
            for i, (attempt, facts) in enumerate(
                zip(ref.point.attempts, row["attempts"], strict=True)
            )
        ],
    }


def changes(
    before: LocalSnapshot,
    after: LocalSnapshot,
    kinds: dict[str, tuple[str, ...]],
) -> dict[str, Fact]:
    return {
        name: fact
        for name, fact in after.facts.items()
        if kinds.get(name)
        and before.facts[name].value is None
        and fact.value is not None
    }


def lost_items(control: LocalSnapshot, current: LocalSnapshot) -> set[str]:
    return {
        name
        for name in ITEMS
        if control.facts[name].value is not None and current.facts[name].value is None
    }


def b5_frames(
    clip: ClipObservation,
    original: MeijiObservations,
    clean_clip: ClipObservation,
    ref: Reference,
    a_end: CourtEnd | None,
    degraded: LocalSnapshot,
) -> list[Row]:
    missing = tuple(
        int(x) for x in np.flatnonzero(clean_clip.track.valid & ~clip.track.valid)
    )
    if not missing:
        return []
    policy = POLICIES["current"]
    frame = point_frame(ref)
    clean = measure_local(clean_clip, original.match, frame, a_end, policy)
    local_losses = lost_items(clean, degraded)
    deciding = clean.facts["deciding_shot"].value or ref.value("deciding_shot")
    hit = next(
        (
            event.frame
            for event in clean_clip.events
            if event.source_event_id == deciding
        ),
        None,
    )
    landing = None
    if hit is not None:
        for event in clean_clip.events:
            if event.in_point and event.frame > hit:
                if event.kind == "bounce":
                    landing = event.frame
                    break
                if event.kind == "shot":
                    break
    start = clean.facts["point_start"].value
    if start is None:
        start = ref.point.start_frame
    end = clean.point.outcome.terminal_frame if clean.point is not None else None
    if end is None:
        end = ref.point.terminal_frame
    if end is None:
        end = max(
            (event.frame for event in clean_clip.events if event.in_point), default=None
        )
    output = []
    for dropped in missing:
        local = (
            measure_local(
                with_dropped_frames(clean_clip, clip, (dropped,)),
                original.match,
                frame,
                a_end,
                policy,
            )
            if local_losses
            else clean
        )
        repaired = (
            measure_local(
                with_dropped_frames(clean_clip, clip, set(missing) - {dropped}),
                original.match,
                frame,
                a_end,
                policy,
            )
            if local_losses
            else degraded
        )
        if hit is not None and landing is not None and hit <= dropped <= landing:
            zone = "deciding_shot_to_landing"
        elif isinstance(start, int) and end is not None:
            zone = "rally" if start <= dropped <= end else "outside_point"
        else:
            zone = "point_boundary_unobserved"
        output.append(
            {
                "frame": dropped,
                "zone": zone,
                "single_drop_hold": sorted(lost_items(clean, local) & local_losses),
                "single_restore_recovered": sorted(
                    local_losses - lost_items(clean, repaired)
                ),
                "blocked_flight_gate": sorted(
                    {
                        name
                        for name in local_losses
                        if any(
                            dropped in gate.frames
                            and gate.kind == "flight_gap"
                            and degraded.point is not None
                            and not set(gate.event_ids).isdisjoint(
                                degraded.point.outcome.evidence_event_ids
                            )
                            and "tracking_gap" in degraded.facts[name].reasons
                            for gate in degraded.gates
                        )
                    }
                ),
            }
        )
    return output


def _serialized_value_set(values: set[Hashable]) -> list[Any]:
    return [json_value(value) for value in sorted(values, key=repr)]


def upper_rows(
    search: SearchResult,
    refs: Sequence[Reference],
    dp: dict[str, Row],
    *,
    distances: Sequence[Distance],
    minimum_only: bool,
) -> Row:
    output = {}
    for distance in distances:
        worlds = search.exists(distance, minimum_only=minimum_only)
        projections = search.minimum_values if minimum_only else search.values
        train = [
            (index, ref) for index, ref in enumerate(refs) if ref.point.split == "train"
        ]
        by_item = {}
        for name in ITEMS:
            eligible = [(i, ref) for i, ref in train if ref.value(name) is not None]
            unique, ambiguous, under, over, disagree = [], [], [], [], []
            dp_confirmed = 0
            for index, ref in eligible:
                clip = ref.point.clip_id
                value = dp[clip]["dp"][name]["value"]
                dp_confirmed += value is not None
                if not worlds:
                    continue
                seen = projections[distance][index][name]
                if len(seen) == 1:
                    unique.append(clip)
                    if value is None:
                        under.append(clip)
                    elif value != json_value(next(iter(seen))):
                        disagree.append(clip)
                elif len(seen) > 1:
                    ambiguous.append(
                        {"clip_id": clip, "values": _serialized_value_set(seen)}
                    )
                    if value is not None:
                        over.append(clip)
                else:
                    raise ValueError("A legal world did not project a required value")
            by_item[name] = {
                "eligible": len(eligible),
                "D": dp_confirmed,
                "U": len(unique) if worlds else None,
                "U_minus_D": len(unique) - dp_confirmed if worlds else None,
                "singleton": unique,
                "ambiguous": ambiguous,
                "dp_confirmed_despite_ambiguity": over,
                "dp_held_without_counterexample": under,
                "dp_singleton_value_disagreement": disagree,
            }
        output[str(distance)] = {
            "legal_worlds_exist": worlds,
            "minimum_rejected_within_distance": search.rejection_by_distance[distance],
            "items": by_item,
        }
    return output


def upper_bound(
    mask: Mask,
    refs: Sequence[Reference],
    observed: MeijiObservations,
    mode: TerminalMode,
    rows: dict[str, Row],
) -> Row:
    distances = (0, 1, 2, 3)
    report_distances: tuple[Distance, ...] = (*distances[1:], "exact")
    result = enumerate_worlds(
        observed.match.setup, refs, mask, mode, distances=distances
    )
    return {
        "train_empty_masks": [
            ref.point.clip_id
            for ref, options in zip(refs, mask.clips, strict=True)
            if ref.point.split == "train" and not options
        ],
        "minimum_rejected": result.minimum_rejected,
        "reference_local_values_rejected": result.rejection_by_distance[0],
        "search": upper_rows(
            result,
            refs,
            rows,
            distances=report_distances,
            minimum_only=True,
        ),
        "all_legal": upper_rows(
            result,
            refs,
            rows,
            distances=report_distances,
            minimum_only=False,
        ),
    }


def _players(
    observed: MeijiObservations,
    document: Row,
) -> PlayerEvidence:
    release = observed.release
    return project_player_evidence(
        document,
        observed.match,
        dataset=release.dataset_id,
        video=release.video_id,
        manifest=release.manifest_sha256,
        sums=release.sha256sums_sha256,
        condition="match_default",
    )


def condition_report(
    root: Path,
    original: MeijiObservations,
    fixed: Row,
    reference: References,
    refs: Sequence[Reference],
    case: Condition,
    mode: TerminalMode,
    clip_policy: ClipPolicy = "variable_points",
    audit_clips: Collection[str] = (),
) -> Row:
    started = perf_counter()
    edited = prepare_condition(root, original, case)
    observed = edited.observed
    document = (
        fixed if case == CONTROL else rebuild_player_observations(root, observed, fixed)
    )
    players = _players(observed, document)
    research_match, opening = _research_opening(observed.match)
    graph = build_graph(
        research_match,
        players,
        terminal_mode=mode,
        clip_policy=clip_policy,
    )
    support = reachability(graph.lattice)
    connected = support.connected
    dp_rejected = support.rejected
    del support
    official = score_match(graph, connected, observed.match, reference, splits=TRAIN)[
        "train"
    ]
    a_end = opening.end if opening is not None else None
    clean_a_end = _opening_end(original.match).end
    rows = {}
    point_audits = {}
    variants: dict[str, list[dict[str, Fact]]] = {
        name: [] for name in POLICIES if name != "current"
    }
    for index, (clip, clean_clip, ref) in enumerate(
        zip(
            observed.match.clips,
            original.match.clips,
            refs,
            strict=True,
        )
    ):
        train = ref.point.split == "train"
        if not train and case != CONTROL:
            continue
        frame = point_frame(ref) if train else None
        local = measure_local(clip, observed.match, frame, a_end, POLICIES["current"])
        item_variants = {}
        for name, policy in POLICIES.items():
            if name == "current":
                continue
            adjusted, edit_gates = patch_time_edits(
                clip,
                clean_clip,
                observed.match,
                edited.edits.get(clip.clip_id, {}),
                policy.time,
            )
            repaired = measure_local(adjusted, observed.match, frame, a_end, policy)
            kinds = {
                item: hold_kinds(local, item, repaired, policy, edit_gates)
                for item in ITEMS
            }
            replaced = changes(local, repaired, kinds)
            variants[name].append(replaced)
            if train:
                item_variants[name] = {
                    "design_holds": {
                        item: detected for item, detected in kinds.items() if detected
                    },
                    "replaced": {
                        item: json_value(fact.value) for item, fact in replaced.items()
                    },
                    "reference_mismatches": {
                        item: {
                            "replacement": json_value(fact.value),
                            "reference": json_value(ref.value(item)),
                        }
                        for item, fact in replaced.items()
                        if ref.value(item) is not None and ref.value(item) != fact.value
                    },
                }
        if not train:
            continue
        if clip.clip_id in audit_clips:
            point_audits[clip.clip_id] = audit_point(
                graph,
                connected,
                index,
                ref,
                clip.track.fps,
            )
        rows[clip.clip_id] = {
            "local": fact_record(local.facts),
            "dp": fact_record(dp_facts(graph, connected, index, frame)),
            "local_gates": [asdict(gate) for gate in local.gates],
            "sensitivities": item_variants,
            "edited_contact_rejections": [
                {
                    "source_event_id": item["source_event_id"],
                    "frame": item["frame"],
                    "flags": item["flags"],
                }
                for item in edited.edits.get(clip.clip_id, {}).get("destinations", [])
                if not item["supported"]
            ],
            "dropped_frames": b5_frames(
                clip,
                original,
                clean_clip,
                ref,
                clean_a_end,
                local,
            )
            if case.axis == "B5"
            else [],
        }
    del connected, graph
    if len(rows) != 47:
        raise ValueError("E001 requires exactly the 47 train output rows")
    upper: Row = {}
    if case == CONTROL:
        chronology = validate_reference(
            observed.match.setup, refs, mode, first_server_is_a=True
        )
        mask = Mask(make_rows(observed.match, players), players.slots, a_end)
        masks = {
            "current": mask,
            **{
                name: mask_with_replacements(mask, substitutions)
                for name, substitutions in variants.items()
            },
            "without_service_court": replace(mask, use_court=False),
            "without_serve_end": replace(mask, use_end=False, opening_a_end=None),
            "without_service_court_or_serve_end": replace(
                mask,
                use_court=False,
                use_end=False,
                opening_a_end=None,
            ),
        }
        for name, variant in masks.items():
            if name in variants and not any(variants[name]):
                # No supported substitutions were found anywhere in this mask.
                upper[name] = dict(upper["current"])
                continue
            upper[name] = upper_bound(variant, refs, observed, mode, rows)
        upper["current"]["train_reference_rejections"] = reference_rejections(
            observed.match.setup,
            refs,
            chronology,
            mask,
            observed.match.clips,
        )
    return {
        "rows": rows,
        "official": official,
        "upper": upper,
        "clip_policy": clip_policy,
        "point_audits": point_audits,
        "reference_replay_verified": case == CONTROL,
        "dp_minimum_rejected": dp_rejected,
        "observation_sha256": digest_json(edited.edits),
        "player_evidence_sha256": digest_json(document),
        "resources": {
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "wall_seconds": perf_counter() - started,
        },
    }


def inventory(rows: Row) -> Row:
    result = {}
    for name in ITEMS:
        reasons: Counter[str] = Counter()
        hold_classes: dict[str, Counter[str]] = {
            key: Counter() for key in POLICIES if key != "current"
        }
        for row in rows.values():
            fact = row["local"][name]
            if fact["value"] is not None:
                continue
            reasons.update(fact["reasons"])
            for key, stats in hold_classes.items():
                kinds = row["sensitivities"][key]["design_holds"].get(name, ())
                stats["design" if kinds else "information"] += 1
                stats.update(kinds)
        result[name] = {"reasons": reasons, "classes": hold_classes}
    return result


def losses(control: Row, trial: Row) -> Row:
    result = {}
    for name in ITEMS:
        stages: Counter[str] = Counter()
        points = {}
        for clip, base in control.items():
            target = base["dp"][name]["value"]
            old_local = base["local"][name]["value"]
            if target is None:
                continue
            current = trial[clip]
            local = current["local"][name]["value"]
            dp = current["dp"][name]["value"]
            if local == target and dp == target:
                stage = "both_retained"
            elif dp == target:
                stage = "dp_retained_only"
            elif local is None and old_local is not None:
                stage = "local_hold"
            elif local == target and dp is None:
                stage = "dp_propagation"
            elif local is None:
                stage = "already_local_hold"
            else:
                stage = "value_changed"
            stages[stage] += 1
            points[clip] = {
                "stage": stage,
                "local_reasons": current["local"][name]["reasons"],
                "dp_reasons": current["dp"][name]["reasons"],
                "dp_changed": dp is not None and dp != target,
            }
        result[name] = {"stages": stages, "points": points}
    return result
