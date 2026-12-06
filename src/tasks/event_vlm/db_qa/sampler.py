"""Class-balanced round-robin sampler for DB-derived QA training rounds."""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from .schema import DbQaQuestionType, DbQaRecord, ProvenanceTier

_T = TypeVar("_T")


@dataclass(frozen=True)
class SampledRecord:
    """One sampled training instance with provenance of repetition and support."""

    round_index: int
    record: DbQaRecord
    source_bucket_support: int
    repeat_index: int


@dataclass(frozen=True)
class SamplingReport:
    """Audit summary of balanced sampling across one or more rounds."""

    seed: int
    rounds: int
    max_per_bucket: int
    max_per_question_type: int
    total_source_records: int
    total_sampled_records: int
    unique_question_ids: int
    unique_points: int
    counts_by_question_type: dict[str, int]
    bucket_support_and_draws: dict[str, dict[str, dict[str, int]]]


def _deterministic_shuffle(items: Sequence[_T], *, seed: int, salt: str) -> list[_T]:
    digest = hashlib.sha256(f"{seed}\0{salt}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    copied = list(items)
    rng.shuffle(copied)
    return copied


def sample_balanced_rounds(
    records: Sequence[DbQaRecord],
    *,
    seed: int = 3668,
    rounds: int = 1,
    max_per_bucket: int = 20,
    max_per_question_type: int = 80,
    allowed_tiers: Sequence[ProvenanceTier] = (
        "tier1_direct",
        "tier2_derived",
        "tier3_uncertain",
    ),
    for_training: bool = True,
) -> tuple[list[SampledRecord], SamplingReport]:
    """Sample balanced rounds without replacement within each round.

    When for_training=True (default), rejects any non-train record to prevent
    accidental val/test leakage into training mixtures.
    """
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if max_per_bucket < 1 or max_per_question_type < 1:
        raise ValueError("max_per_bucket and max_per_question_type must be >= 1")
    if for_training:
        non_train = sorted({r.split for r in records if r.split != "train"})
        if non_train:
            raise ValueError(
                f"Training sampler requires split='train' only; found splits: {non_train}"
            )

    tier_set = set(allowed_tiers)
    filtered = [r for r in records if r.provenance_tier in tier_set]

    by_qtype_bucket: dict[DbQaQuestionType, dict[str, list[DbQaRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in filtered:
        by_qtype_bucket[rec.question_type][rec.answer.answer_bucket].append(rec)

    # Maintain per-bucket rotating queues so subsequent rounds pick unseen majority items first.
    bucket_queues: dict[tuple[str, str], list[DbQaRecord]] = {}
    bucket_cursors: dict[tuple[str, str], int] = {}
    bucket_support: dict[tuple[str, str], int] = {}
    for qtype, buckets in sorted(by_qtype_bucket.items()):
        for bucket, items in sorted(buckets.items()):
            ordered = sorted(items, key=lambda r: r.question_id)
            bucket_queues[(qtype, bucket)] = _deterministic_shuffle(
                ordered, seed=seed, salt=f"{qtype}|{bucket}"
            )
            bucket_cursors[(qtype, bucket)] = 0
            bucket_support[(qtype, bucket)] = len(ordered)

    sampled: list[SampledRecord] = []
    seen_counts: Counter[str] = Counter()
    draws_by_qtype_bucket: dict[str, Counter[str]] = defaultdict(Counter)

    for round_idx in range(rounds):
        for qtype in sorted(by_qtype_bucket.keys()):
            bucket_names = sorted(by_qtype_bucket[qtype].keys())
            bucket_names = _deterministic_shuffle(
                bucket_names, seed=seed + round_idx, salt=f"round:{round_idx}|{qtype}"
            )
            picked_for_qtype: list[DbQaRecord] = []
            picked_per_bucket: Counter[str] = Counter()

            # Round-robin across buckets without replacement within the round.
            progressed = True
            while progressed and len(picked_for_qtype) < max_per_question_type:
                progressed = False
                for bucket in bucket_names:
                    if len(picked_for_qtype) >= max_per_question_type:
                        break
                    key = (qtype, bucket)
                    support = bucket_support[key]
                    if picked_per_bucket[bucket] >= min(max_per_bucket, support):
                        continue
                    queue = bucket_queues[key]
                    cursor = bucket_cursors[key]
                    rec = queue[cursor % len(queue)]
                    bucket_cursors[key] = cursor + 1
                    picked_for_qtype.append(rec)
                    picked_per_bucket[bucket] += 1
                    progressed = True

            for rec in picked_for_qtype:
                seen_counts[rec.question_id] += 1
                draws_by_qtype_bucket[qtype][rec.answer.answer_bucket] += 1
                sampled.append(
                    SampledRecord(
                        round_index=round_idx,
                        record=rec,
                        source_bucket_support=bucket_support[
                            (qtype, rec.answer.answer_bucket)
                        ],
                        repeat_index=seen_counts[rec.question_id],
                    )
                )

    counts_by_qtype: dict[str, int] = {
        str(k): v
        for k, v in sorted(Counter(s.record.question_type for s in sampled).items())
    }
    bucket_summary: dict[str, dict[str, dict[str, int]]] = {}
    for (qtype_key, bucket), support in sorted(bucket_support.items()):
        bucket_summary.setdefault(qtype_key, {})[bucket] = {
            "source_support": support,
            "drawn": draws_by_qtype_bucket[qtype_key][bucket],
        }

    report = SamplingReport(
        seed=seed,
        rounds=rounds,
        max_per_bucket=max_per_bucket,
        max_per_question_type=max_per_question_type,
        total_source_records=len(filtered),
        total_sampled_records=len(sampled),
        unique_question_ids=len({s.record.question_id for s in sampled}),
        unique_points=len({s.record.match_point_key for s in sampled}),
        counts_by_question_type=counts_by_qtype,
        bucket_support_and_draws=bucket_summary,
    )
    return sampled, report
