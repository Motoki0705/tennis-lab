from __future__ import annotations

import pytest

from src.tasks.event_vlm.domain_corpus.wide_audit import (
    STRATA,
    audit_draw,
    comparison_can_advance,
    comparison_defect_counts,
    score_audit,
    train_yield,
    upper_bound,
)
from src.tasks.event_vlm.domain_corpus.wide_pilot import _hold_above_budget


def _row(identifier: str, group: str, **overrides: object) -> dict:
    return {
        "id": identifier,
        "group_id": group,
        "sport": "tennis",
        "language": "ja",
        "disposition": "candidate",
        "reason": "context_relevant",
        "risks": (),
        "split": "train",
        "tokens": 11,
    } | overrides


def test_group_draw_freezes_censuses_and_keeps_every_section() -> None:
    candidates = [_row(f"picked-{i}", f"original-{i}") for i in range(61)]
    candidates.append(
        _row("another-section", "original-1", risks=("rule_application",))
    )
    omitted = [
        _row(
            f"omitted-{i}",
            f"excluded-{i}",
            disposition="excluded",
            reason="no_play_description",
        )
        for i in range(25)
    ]
    assets = _row("gt", "eval", disposition="excluded", reason="evaluation_text_exact")
    rows = [
        *candidates,
        *omitted,
        assets,
        _row("small", "soft-ja", sport="soft_tennis"),
    ]
    draw = audit_draw(rows, "a" * 64, "comparison")
    assert draw == audit_draw(reversed(rows), "a" * 64, "comparison")
    layer = draw["layers"]["tennis.ja"]
    assert layer["candidate_groups"] == 61
    assert len(layer["comparison_groups"]) == 59
    assert layer["required_full_review_groups"] == ["original-1"]
    assert layer["sections"]["candidate"]["original-1"] == [
        "another-section",
        "picked-1",
    ]
    assert layer["excluded_groups"] == 25
    assert len(layer["excluded_sample_groups"]) == 24
    assert len(layer["recheck_groups"]) == 9
    assert draw["layers"]["soft_tennis.ja"]["comparison_groups"] == ["soft-ja"]


def test_passing_a_comparison_is_distinct_from_accepting_its_train_rows() -> None:
    digest = "a" * 64
    sections = []
    for layer in STRATA:
        sport, language = layer.split(".")
        sections.append(_row(layer, layer, sport=sport, language=language))
    sections.append(_row("dev-section", "dev-original", split="dev"))
    judgments = {row["id"]: {"outcome": "pass", "findings": []} for row in sections}
    for stage in ("comparison", "acceptance"):
        draw = audit_draw(sections, digest, stage)
        rechecks = {
            sid: judgments[sid]
            for value in draw["layers"].values()
            for group in value["recheck_groups"]
            for sid in value["sections"]["candidate"][group]
        }
        score = score_audit(draw, judgments, rechecks)
        evidence = train_yield({"sections": sections}, draw, score, judgments, rechecks)
        assert comparison_can_advance(score, digest) == (stage == "comparison")
        assert all(row["observed_pass_train_tokens"] == 11 for row in evidence.values())
        assert {row["accepted_train_tokens"] for row in evidence.values()} == (
            {11} if stage == "acceptance" else {0}
        )
    assert not comparison_can_advance(score, "b" * 64)


def test_comparison_recount_recomputes_the_determinate_groups() -> None:
    findings = {
        "framing": "irrelevant_to_play",
        "identifiers": "unnecessary_identifiers",
        "edition": "edition_or_rule_scope",
    }
    rows = [_row("confirmed", "confirmed")]
    judgments = {"confirmed": {"outcome": "pass", "findings": []}}
    for group, finding in findings.items():
        rows.extend([_row(group, group), _row(f"unclear-{group}", group)])
        judgments[group] = {"outcome": "major", "findings": [finding]}
        judgments[f"unclear-{group}"] = {
            "outcome": "unconfirmed",
            "findings": ["missing_original"],
        }
    draw = audit_draw(rows, "a" * 64, "comparison")
    counts = comparison_defect_counts(draw, judgments)["tennis.ja"]
    assert {
        name: (value["major_groups"], value["determinate"])
        for name, value in counts.items()
    } == {"recorded": (3, 4), "preregistered": (2, 3), "parent_analysis": (1, 2)}


def test_audit_counts_one_group_defect_and_reports_interreview_disagreement() -> None:
    draw = audit_draw(
        [
            _row("one", "same"),
            _row("two", "same"),
            _row(
                "miss", "another", disposition="excluded", reason="no_play_description"
            ),
        ],
        "a" * 64,
        "comparison",
    )
    judgments = {
        "one": {"outcome": "major", "findings": ["wrong_sport"]},
        "two": {"outcome": "major", "findings": ["wrong_sport"]},
        "miss": {"outcome": "recoverable", "findings": ["related"]},
    }
    layer = draw["layers"]["tennis.ja"]
    independently = {
        sid: dict(judgments[sid])
        for group in layer["recheck_groups"]
        for cohort in layer["sections"].values()
        for sid in cohort.get(group, ())
    }
    sid = next(iter(independently))
    independently[sid] = (
        {"outcome": "ineligible", "findings": []}
        if sid == "miss"
        else {"outcome": "pass", "findings": []}
    )
    report = score_audit(draw, judgments, independently)["layers"]["tennis.ja"]
    assert report["major_groups"] == 1
    assert report["major_types"] == {"wrong_sport": 1}
    assert report["excluded_miss_groups"] == 1
    assert report["recheck_group_agreement"] == 0
    assert upper_bound(0, 59) == pytest.approx(0.04950761)
    assert upper_bound(0, 86, 0.0125) == pytest.approx(0.04967742)
    assert upper_bound(0, 0) is None


def test_cap_preserves_sparse_groups_without_truncating_others() -> None:
    rows = [
        _row("a", "hard-1"),
        _row("b", "hard-1"),
        _row("c", "hard-2"),
        _row("d", "sparse", sport="soft_tennis"),
        _row("e", "test", split="test"),
    ]
    assert _hold_above_budget(rows, 33) in ({"a", "b"}, {"c"})
    assert rows[0]["disposition"] == rows[1]["disposition"]
    assert rows[3]["disposition"] == rows[4]["disposition"] == "candidate"
    assert (
        sum(
            row["tokens"]
            for row in rows
            if row["disposition"] == "candidate" and row["split"] == "train"
        )
        <= 33
    )
