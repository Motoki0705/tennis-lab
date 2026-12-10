"""Evaluate S4's geometric line calls against the outcome GT and returned shots.

The references cover different shots, so each one is reported separately:

* ``gt_terminal_out``: the GT's deciding contact of an out terminal cause.
* ``gt_terminal_in``: the GT's deciding contact of an unreturned point, which
  the opponent never touched and therefore landed in.
* ``gt_serve``: GT serve attempts called in or out long, wide or both.
* ``returned_in``: an opponent's return after a annotated first bounce.
  Pre-bounce replies and unresolved order are tracked separately.

Statistics bind contacts without an outcome GT policy. The evaluator uses the
policy to select GT labels as comparison references.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from src.tennis_scene.analytics.sequence_outcomes import events_for_point
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_inputs import (
    Contact,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_outcome_gt import (
    OutcomeGtPolicy,
    gt_attempt_unknown_reason,
    select_outcome_gt,
)
from src.tennis_scene.analytics.statistics_outcomes import annotated_return_orders

EVALUATION_VERSION = "geometry_line_call_eval.v2"
OUT_CALLS = ("out_long", "out_wide", "out_both")
DECISIVE_CALLS = ("in", *OUT_CALLS)
REFERENCE_SOURCES = ("gt_terminal_out", "gt_terminal_in", "gt_serve", "returned_in")
# Each pooled set pairs out references with in references for out P/R/F1.
POOLED_SETS = {
    "gt_terminal": ("gt_terminal_out", "gt_terminal_in"),
    "gt_terminal_out_vs_returned_in": ("gt_terminal_out", "returned_in"),
    "gt_serve": ("gt_serve", "gt_serve"),
}
MARGIN_BANDS = (
    (0.05, "<0.05m"),
    (0.15, "0.05-0.15m"),
    (0.30, "0.15-0.30m"),
    (0.50, "0.30-0.50m"),
)
_LAST_BAND = ">=0.50m"


@dataclass(frozen=True)
class Reference:
    source: str
    label: str
    contact: Contact
    split: str
    detail: str | None = None


def geometry_call(contact: Contact) -> str:
    """The geometry outcome of a contact, naming why no call exists."""
    geometry = contact.geometry
    if geometry is None:
        return "geometry_missing"
    if geometry["landing_source_kind"] is None:
        return f"missing:{geometry['landing_missing_reason']}"
    if geometry["landing_source_kind"] != "observed":
        return "estimated_landing"
    return str(geometry["landing_result"])


def margin_band(contact: Contact) -> str | None:
    geometry = contact.geometry
    if geometry is None or geometry["line_margin_m"] is None:
        return None
    margin = abs(geometry["line_margin_m"])
    return next((name for edge, name in MARGIN_BANDS if margin < edge), _LAST_BAND)


def _return_orders(tables: Tables, contacts: Iterable[Contact]) -> dict[int, str]:
    events = group_rows(tables["ball_events"], "clip_id")
    points = group_rows(tables["points"], "clip_id")
    observations = {}
    for clip in tables["clips"]:
        ordered = sorted(
            events.get(clip["id"], ()), key=lambda event: (event["frame"], event["id"])
        )
        in_clip = points.get(clip["id"], ())
        for point in in_clip:
            observations.update(
                annotated_return_orders(clip, events_for_point(ordered, point, len(in_clip)))
            )
    result = {}
    for contact in contacts:
        if contact.exclusion is not None:
            continue
        orders = {
            observations[view.id] for view in contact.views if view.id in observations
        }
        if orders:
            result[contact.id] = orders.pop() if len(orders) == 1 else "order_unknown"
    return result


def line_call_references(
    tables: Tables, policy: OutcomeGtPolicy
) -> tuple[list[Reference], dict[str, Any]]:
    data = statistics_input(tables)
    clips = {row["id"]: row for row in tables["clips"]}
    by_event = {view.id: contact for contact in data.contacts for view in contact.views}

    def split(contact: Contact) -> str:
        return str(clips[contact.views[0].event["clip_id"]]["split"])

    references = []
    skipped: Counter[str] = Counter()
    for point in select_outcome_gt(tables, policy).values():
        label = point.label
        if point.hold is not None:
            skipped[point.hold] += 1
            continue
        cause = label["terminal_cause"]
        contact = by_event.get(label["deciding_contact_event_id"])
        if cause in OUT_CALLS or cause == "unreturned":
            if contact is None:
                skipped["terminal_gt_contact_unbound"] += 1
            elif contact.exclusion is not None:
                skipped["terminal_gt_contact_excluded"] += 1
            else:
                references.append(
                    Reference(
                        "gt_terminal_out" if cause in OUT_CALLS else "gt_terminal_in",
                        cause if cause in OUT_CALLS else "in",
                        contact,
                        split(contact),
                        label["cause_detail"],
                    )
                )
        for attempt in point.attempts:
            if (reason := gt_attempt_unknown_reason(attempt)) is not None:
                skipped[reason] += 1
                continue
            target = by_event.get(attempt["ball_event_id"])
            result, fault = attempt["result"], attempt["fault_cause"]
            reference = (
                "in" if result == "in" else fault if fault in OUT_CALLS else None
            )
            if reference is None:
                skipped[f"serve_{result}_{fault or 'no_landing_call'}"] += 1
            elif target is None or target.exclusion is not None:
                skipped["serve_contact_unavailable"] += 1
            else:
                references.append(
                    Reference(
                        "gt_serve",
                        reference,
                        target,
                        split(target),
                        attempt["result_basis"],
                    )
                )
    orders = _return_orders(tables, data.contacts)
    for contact in data.contacts:
        if orders.get(contact.id) == "after_bounce":
            references.append(
                Reference(
                    "returned_in",
                    "in",
                    contact,
                    split(contact),
                    contact.role or "role_unknown",
                )
            )
    return references, {
        "gt_labels_skipped_by_reason": dict(sorted(skipped.items())),
        "returned_contact_order": dict(sorted(Counter(orders.values()).items())),
        "selection_bias": _selection_bias(data.contacts, references),
        "observed_landings_by_margin_band": _observed_landings(data.contacts),
    }


def _binary(call: str) -> str | None:
    if call == "in":
        return "in"
    return "out" if call in OUT_CALLS else None


def _source_report(references: list[Reference]) -> dict[str, Any]:
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    bands: dict[str, Counter[str]] = defaultdict(Counter)
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    by_detail: dict[str, Counter[str]] = defaultdict(Counter)
    for reference in references:
        call = geometry_call(reference.contact)
        confusion[reference.label][call] += 1
        by_split[reference.split][call] += 1
        if reference.detail is not None:
            by_detail[reference.detail][call] += 1
        band = margin_band(reference.contact)
        if band is None:
            continue
        expected = "out" if reference.label in OUT_CALLS else "in"
        bands[band]["calls" if call in DECISIVE_CALLS else call] += 1
        if call in DECISIVE_CALLS and _binary(call) != expected:
            bands[band]["errors"] += 1
    decisive = sum(
        count
        for row in confusion.values()
        for call, count in row.items()
        if call in DECISIVE_CALLS
    )
    return {
        "references": len(references),
        "decisive_calls": decisive,
        "coverage": _ratio(decisive, len(references)),
        **_out_call_summary(confusion),
        "confusion": {
            key: dict(sorted(row.items())) for key, row in sorted(confusion.items())
        },
        "by_split": {
            key: dict(sorted(row.items())) for key, row in sorted(by_split.items())
        },
        "by_detail": {
            key: dict(sorted(row.items())) for key, row in sorted(by_detail.items())
        },
        "margin_bands": {
            name: {
                **dict(sorted(bands[name].items())),
                "error_rate": bands[name]["errors"] / bands[name]["calls"]
                if bands[name]["calls"]
                else None,
            }
            for name in (*(name for _, name in MARGIN_BANDS), _LAST_BAND)
            if name in bands
        },
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _out_call_summary(
    confusion: Mapping[str, Counter[str]],
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for label, calls in confusion.items():
        positive = label in OUT_CALLS
        for call, count in calls.items():
            binary = _binary(call)
            if binary is None:
                key = (
                    "out_reference_without_call"
                    if positive
                    else "in_reference_without_call"
                )
            elif binary == "out":
                key = "tp" if positive else "fp"
                if positive:
                    subtype = "subtype_match" if call == label else "subtype_mismatch"
                    counts[subtype] += count
            else:
                key = "fn" if positive else "tn"
            counts[key] += count
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return {
        **{key: counts[key] for key in ("tp", "fp", "fn", "tn")},
        "out_reference_without_call": counts["out_reference_without_call"],
        "in_reference_without_call": counts["in_reference_without_call"],
        "subtype_match": counts["subtype_match"],
        "subtype_mismatch": counts["subtype_mismatch"],
        "out_precision": _ratio(tp, tp + fp),
        "out_recall": _ratio(tp, tp + fn),
        "out_f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def _pooled(
    positives: Iterable[Reference], negatives: Iterable[Reference]
) -> dict[str, Any]:
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for references, positive in ((positives, True), (negatives, False)):
        for reference in references:
            if (reference.label in OUT_CALLS) == positive:
                confusion[reference.label][geometry_call(reference.contact)] += 1
    return _out_call_summary(confusion)


def _selection_bias(
    contacts: Iterable[Contact], references: list[Reference]
) -> dict[str, Any]:
    """Compare returned-in references with every observed non-serve landing."""
    returned = {
        reference.contact.id
        for reference in references
        if reference.source == "returned_in" and reference.contact.role != "serve"
    }
    groups: dict[str, list[Contact]] = defaultdict(list)
    for contact in contacts:
        if contact.exclusion is not None or contact.role == "serve":
            continue
        if geometry_call(contact) in (*DECISIVE_CALLS, "uncertain"):
            groups[
                "returned_in" if contact.id in returned else "other_observed"
            ].append(contact)
    report: dict[str, Any] = {}
    for name, members in sorted(groups.items()):
        calls = Counter(geometry_call(contact) for contact in members)
        report[name] = {
            "landings": len(members),
            "calls": dict(sorted(calls.items())),
            "uncertain_rate": _ratio(calls["uncertain"], len(members)),
            "out_call_rate": _ratio(
                sum(calls[call] for call in OUT_CALLS), len(members)
            ),
            "margin_bands": dict(
                sorted(
                    Counter(str(margin_band(contact)) for contact in members).items()
                )
            ),
            "landing_depth": dict(
                sorted(
                    Counter(
                        str(contact.bins.get("landing_depth")) for contact in members
                    ).items()
                )
            ),
            "landing_lane": dict(
                sorted(
                    Counter(
                        str(contact.bins.get("landing_lane")) for contact in members
                    ).items()
                )
            ),
            "roles": dict(
                sorted(Counter(str(contact.role) for contact in members).items())
            ),
        }
    return report


def _observed_landings(contacts: Iterable[Contact]) -> dict[str, Any]:
    """Every observed landing by margin band, to size a near-line reference."""
    counts: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for contact in contacts:
        call = geometry_call(contact)
        if contact.exclusion is not None or call not in (*DECISIVE_CALLS, "uncertain"):
            continue
        role = "serve" if contact.role == "serve" else "non_serve"
        counts[role][str(margin_band(contact))][call] += 1
    return {
        role: {band: dict(sorted(row.items())) for band, row in sorted(bands.items())}
        for role, bands in sorted(counts.items())
    }


def evaluate_line_calls(tables: Tables, policy: OutcomeGtPolicy) -> Row:
    """Report geometry line calls by reference source under one GT policy."""
    references, details = line_call_references(tables, policy)
    by_source: dict[str, list[Reference]] = defaultdict(list)
    for reference in references:
        by_source[reference.source].append(reference)
    return {
        "evaluation_version": EVALUATION_VERSION,
        "outcome_gt_policy": policy.to_json(),
        "sources": {
            source: _source_report(by_source[source]) for source in REFERENCE_SOURCES
        },
        "returned_in_by_role": {
            role: _source_report(
                [
                    reference
                    for reference in by_source["returned_in"]
                    if reference.detail == role
                ]
            )
            for role in sorted(
                {str(reference.detail) for reference in by_source["returned_in"]}
            )
        },
        "pooled_out_calls": {
            name: _pooled(by_source[positive], by_source[negative])
            for name, (positive, negative) in POOLED_SETS.items()
        },
        **details,
    }
