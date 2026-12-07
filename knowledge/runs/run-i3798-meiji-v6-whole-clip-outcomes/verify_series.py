"""Compare the persisted series facts against the standard ledger audit references."""

from collections import Counter
from dataclasses import asdict, replace

from src.tennis_scene.analytics.facts.audit import ReferenceStatus, judge
from src.tennis_scene.analytics.facts.audit_cli import _native_identity_reference
from src.tennis_scene.analytics.facts.contracts import Decision, FactKind, SourceKind
from src.tennis_scene.analytics.facts.references import (
    References,
    comparison_identity_value,
    for_scored_splits,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import ServeEvidenceBasis

SCORED = frozenset(("train", "val"))
KINDS = frozenset(
    (
        FactKind.POINT_WINNER,
        FactKind.POINT_WINNER_PAIR,
        FactKind.SCORE_BEFORE,
        FactKind.SCORE_AFTER,
        FactKind.TERMINAL_CAUSE,
        FactKind.SERVE_NUMBER,
        FactKind.SERVE_RESULT,
    )
)
GT_TABLES = (
    "point_outcome_gt_releases",
    "point_outcome_gt_labels",
    "point_outcome_gt_serve_attempts",
)
SERIES_SOURCES = frozenset(
    (SourceKind.MATCH_SEQUENCE, SourceKind.AUTO_SCORE, SourceKind.POINT_RULE)
)


def source(row):
    if row.value is None and row.prediction is not None:
        return row.prediction.source.kind
    return row.source.kind


def _key(row):
    subject = row.subject
    return (
        subject.clip_id,
        row.kind,
        subject.source_event_id,
        None if subject.source_event_id else subject.match_point_key,
        row.source.table,
        row.source.field,
    )


def _catalog(target, truth, policy, annotation):
    target = for_scored_splits({**dict.fromkeys(GT_TABLES, []), **target}, SCORED)
    return References(target, truth, {}, "", policy, annotation=annotation)


def _judge(row, catalog, mapping):
    ref = catalog.for_record(row)
    event_id = row.subject.event_id
    event = catalog.target_events.get(event_id) if event_id is not None else None
    if (
        ref.status == ReferenceStatus.INDEPENDENT
        and row.kind == FactKind.SERVE_RESULT
        and source(row) == SourceKind.MATCH_SEQUENCE
        and event is not None
        and event["event_source"] == "annotation"
        and any(
            witness.evidence.get("result_basis") == ServeEvidenceBasis.RETURNED
            for witness in ref.witnesses
        )
    ):
        # A GT result derived from an annotated return shares the sequence's
        # service observations. Keep it out of the independent denominator.
        ref = replace(ref, status=ReferenceStatus.SAME_SOURCE)
    return judge(
        row, ref, lambda fact, value: comparison_identity_value(fact, value, mapping)
    )


def _held_winner_groups(ledger, catalog, mapping):
    groups = {split: {} for split in sorted(SCORED)}
    for row in ledger.records:
        split = row.subject.split
        if (
            split not in SCORED
            or row.kind != FactKind.POINT_WINNER
            or row.decision != Decision.HELD
        ):
            continue
        group = groups[split].setdefault(
            row.hold_reason, {"held": 0, "predicted": 0, "compared": 0, "correct": 0}
        )
        group["held"] += 1
        if row.prediction is None:
            continue
        group["predicted"] += 1
        result = _judge(row, catalog, mapping)
        if result.correct is not None:
            group["compared"] += 1
            group["correct"] += int(result.correct)
    return groups


def compare_series(orig, candidate, old_ledger, new_ledger, truth, policy, benchmark):
    truth = for_scored_splits(truth, SCORED)
    annotation = None
    if not any(
        row["evidence_json"].get("source") == "annotation"
        for row in truth["player_identity_maps"]
    ):
        annotation = _native_identity_reference(benchmark, truth["clips"])
    before = _catalog(orig, truth, policy, annotation)
    _, mapping = before.for_ledger(old_ledger, SCORED)
    after = _catalog(candidate, truth, policy, annotation)
    old = {
        _key(row): row
        for row in old_ledger.records
        if row.subject.split in SCORED and row.kind in KINDS
    }
    # Predicted facts and reference labels can share the same clip, serve and
    # field name. The store keeps them in distinct tables.
    if len(old) != sum(
        row.subject.split in SCORED and row.kind in KINDS for row in old_ledger.records
    ):
        raise ValueError("Baseline series rows need an unambiguous comparison key")
    records = []
    aggregates = {split: Counter() for split in SCORED}
    for row in new_ledger.records:
        split = row.subject.split
        if (
            split not in SCORED
            or row.kind not in KINDS
            or source(row) not in SERIES_SOURCES
        ):
            continue
        previous = old.get(_key(row))
        result = _judge(row, after, mapping)
        ref = result.reference
        value = (
            row.value
            if row.value is not None
            else row.prediction.value
            if row.prediction
            else None
        )
        status = (
            "correct"
            if result.correct is True
            else "wrong"
            if result.correct is False
            else result.reference.status.value
            if value is not None
            else "undecided"
        )
        if status == ReferenceStatus.SAME_SOURCE.value:
            normalized = comparison_identity_value(row, value, mapping)
            status += (
                "_agrees"
                if any(witness.value == normalized for witness in ref.witnesses)
                else "_disagrees"
            )
        new_value = row.decision == Decision.CONFIRMED and (
            previous is None
            or previous.decision != Decision.CONFIRMED
            or previous.value != row.value
        )
        changed = previous is not None and (previous.value, previous.decision) != (
            row.value,
            row.decision,
        )
        label = "new_or_changed_confirmation" if new_value else row.decision.value
        aggregates[split][(row.kind.value, label, status)] += 1
        records.append(
            {
                "split": split,
                "clip": row.subject.clip_id,
                "kind": row.kind.value,
                "source": asdict(row.source),
                "source_event": row.subject.source_event_id,
                "before": previous.value if previous else None,
                "value": row.value,
                "prediction": row.prediction.value if row.prediction else None,
                "hold": row.hold_reason,
                "status": status,
                "new_confirmation": new_value,
                "confirmation_changed": changed,
                "reference_values": [witness.value for witness in ref.witnesses],
                "reference_sources": sorted(
                    {witness.source for witness in ref.witnesses}
                ),
                "reference_reason": ref.reason,
                "prediction_evidence": (row.metadata or {}).get("prediction_path"),
            }
        )
    return {
        "counts": {
            split: [
                {"kind": kind, "group": group, "status": status, "count": count}
                for (kind, group, status), count in sorted(aggregates[split].items())
            ]
            for split in sorted(SCORED)
        },
        "train_identity_map": mapping,
        "held_winner_predictions": {
            "before": _held_winner_groups(old_ledger, before, mapping),
            "after": _held_winner_groups(new_ledger, after, mapping),
        },
        "records": records,
    }
