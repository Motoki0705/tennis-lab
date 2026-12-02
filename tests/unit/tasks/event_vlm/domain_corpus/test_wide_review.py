from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import file_hash
from src.tasks.event_vlm.domain_corpus.wide_review import (
    LIMITS,
    _check_budget,
    _check_judgments,
    _check_packet,
    _original_fields,
    _reusable_decisions,
)


def test_review_packet_hash_pins_exact_contents(tmp_path: Path) -> None:
    packet = tmp_path / "packets" / "tennis.ja-recheck-001"
    packet.mkdir(parents=True)
    document = packet / "packet.json"
    document.write_text("original\n")
    batch = {"id": packet.name, "files": {document.name: file_hash(document)}}
    assert _check_packet(tmp_path, batch) == packet
    document.write_text("changed\n")
    with pytest.raises(ValueError, match="review packet changed"):
        _check_packet(tmp_path, batch)
    document.write_text("original\n")
    (packet / "prior-judgments.json").write_text("{}")
    with pytest.raises(ValueError, match="packet directory changed"):
        _check_packet(tmp_path, batch)


def test_review_outcomes_must_cover_every_section_in_the_original_cohort() -> None:
    packet = {
        "sections": [
            {"id": "found", "cohort": "candidate"},
            {"id": "missed", "cohort": "excluded"},
        ]
    }
    candidate = {"id": "found", "outcome": "pass", "findings": []}
    excluded = {
        "id": "missed",
        "outcome": "recoverable",
        "findings": ["recoverable_prose"],
    }
    verified = _check_judgments(packet, {"judgments": [candidate, excluded]})
    assert verified["missed"]["outcome"] == "recoverable"
    with pytest.raises(ValueError, match="cover the fixed packet"):
        _check_judgments(packet, {"judgments": [excluded]})
    with pytest.raises(ValueError, match="invalid audit judgment"):
        _check_judgments(
            packet, {"judgments": [candidate, excluded | {"outcome": "pass"}]}
        )
    with pytest.raises(ValueError, match="invalid audit judgment"):
        _check_judgments(packet, {"judgments": [candidate, candidate]})


def test_audit_budget_is_cumulative_and_charged_before_dispatch() -> None:
    measured = dict.fromkeys(LIMITS, 0)
    measured["uncached_input_tokens"] = LIMITS["uncached_input_tokens"] - 10
    reserve = dict.fromkeys(LIMITS, 10)
    _check_budget({"token_totals": measured}, reserve)
    with pytest.raises(ValueError, match="uncached_input_tokens"):
        _check_budget(
            {"token_totals": measured}, reserve | {"uncached_input_tokens": 11}
        )
    with pytest.raises(ValueError, match="measured=None"):
        _check_budget({"token_totals": measured | {"output_tokens": None}}, reserve)


def test_source_edits_preserve_the_original_and_all_inline_qualifiers() -> None:
    first = (
        "The test was performed in the competition venue under the study's protocol. "
    )
    focus = "ボールを打つ。"
    rest = " The measured outcome covered every repetition in the recorded study. " * 5
    text = first + focus + rest
    original = first + "ボールを[[右手で]]打つ。" + rest + "<ref>source</ref>"
    assert _original_fields(text, text) == {"original_edits": []}
    assert _original_fields(text, None) == {"original": None}
    edits = _original_fields(text, original)["original_edits"]
    reconstructed = text
    for edit in reversed(edits):
        reconstructed = (
            reconstructed[: edit["start"]]
            + edit["original"]
            + reconstructed[edit["end"] :]
        )
    assert reconstructed == original


def test_comparison_reuse_preserves_the_independent_role() -> None:
    draw = {
        "layers": {
            "tennis.ja": {
                "sections": {
                    "candidate": {"a": ["first"], "b": ["second"], "c": ["third"]},
                    "excluded": {"a": ["omitted"]},
                },
                "recheck_groups": ["a", "b"],
            }
        }
    }
    first_pass = {
        "primary": dict.fromkeys(
            ("first", "second", "third", "omitted", "out_of_draw")
        ),
        "recheck": dict.fromkeys(("first", "third")),
    }
    assert _reusable_decisions(draw, first_pass) == {
        "primary": ["first", "omitted", "second", "third"],
        "recheck": ["first"],
    }
