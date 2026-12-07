"""Broad-review output validation and read-only compatibility for old records."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".agents/ops"))
policy = importlib.import_module("lib.ops_review.parent_review_policy")
marker, parse_output, records = policy.marker, policy.parse_output, policy.records


def output() -> dict:
    return {
        "summary": "Fix required",
        "blockers": [
            {
                "prs": [11, 12],
                "title": "Incorrect result",
                "detail": "Static analysis shows an invalid result",
            }
        ],
        "minors": [],
        "unchecked": [],
    }


@pytest.mark.parametrize(
    "mutation",
    [
        "keys",
        "legacy_format",
        "missing_blockers",
        "unknown_pr",
        "duplicate_pr",
        "boolean_pr",
        "empty_detail",
        "finding_keys",
        "unknown_minor_pr",
        "too_many_minors",
        "empty_unchecked",
        "unchecked_is_list",
    ],
)
def test_invalid_review_output_is_rejected(mutation: str) -> None:
    value = output()
    if mutation == "keys":
        value["coverage"] = "reviewed"
    elif mutation == "legacy_format":
        value = {"verdict": "approve", "summary": "Reviewed", "major": []}
    elif mutation == "missing_blockers":
        del value["blockers"]
    elif mutation == "unknown_pr":
        value["blockers"][0]["prs"] = [13]
    elif mutation == "duplicate_pr":
        value["blockers"][0]["prs"] = [11, 11]
    elif mutation == "boolean_pr":
        value["blockers"][0]["prs"] = [11, True]
    elif mutation == "empty_detail":
        value["blockers"][0]["detail"] = " "
    elif mutation == "finding_keys":
        value["blockers"][0]["severity"] = "minor"
    elif mutation == "unknown_minor_pr":
        value["minors"] = [{**value["blockers"][0], "prs": [13]}]
    elif mutation == "too_many_minors":
        value["minors"] = value["blockers"] * 4
    elif mutation == "empty_unchecked":
        value["unchecked"] = [" "]
    elif mutation == "unchecked_is_list":
        value["unchecked"] = "Tests were unavailable"
    with pytest.raises(ValueError):
        parse_output(json.dumps(value), [11, 12])


def test_output_keeps_minor_and_unchecked_items_and_rejects_duplicate_keys() -> None:
    assert parse_output(json.dumps(output()), [11, 12]) == output()
    value = {
        **output(),
        "blockers": [],
        "minors": output()["blockers"] * 3,
        "unchecked": ["CI log was unavailable"],
    }
    assert parse_output(json.dumps(value), [11, 12]) == value
    with pytest.raises(ValueError, match="duplicate"):
        parse_output(
            '{"blockers":[{}],"blockers":[],"summary":"x","minors":[],"unchecked":[]}',
            [11],
        )


@pytest.mark.parametrize("field", ["blockers", "minors"])
def test_cross_finding_keeps_reviewed_prs_and_deduplicates_references(
    field: str,
) -> None:
    value = output()
    value[field] = [{**value["blockers"][0], "prs": [13, 12, 15, 13, 11, 15]}]
    finding = parse_output(json.dumps(value), [11, 12])[field][0]
    assert finding == {
        **output()["blockers"][0],
        "prs": [12, 11],
        "related_prs": [13, 15],
    }


@pytest.mark.parametrize(
    "kind", ["result", "adoption", "pending", "pr", "resolution", "evidence"]
)
def test_historical_records_are_display_only(kind: str) -> None:
    value = {
        "schema_version": 1,
        "kind": kind,
        "review_run_id": "legacy",
        "parent_issue": 1,
        "request_sha256": "historical value retained",
        "coverage": "reviewed",
    }
    before = copy.deepcopy(value)
    comment = {"user": {"login": "operator"}, "body": marker(value)}
    assert records([comment], "operator") == [before]
    assert records([comment], "other") == []
    assert (
        records([{**comment, "body": "quoted\n" + comment["body"]}], "operator") == []
    )
    assert value == before


def test_runner_schema_matches_the_review_fields_and_minor_cap() -> None:
    path = Path(__file__).resolve().parents[3] / ".agents/ops/review/result_schema.json"
    schema = json.loads(path.read_text())
    assert set(schema["required"]) == {"summary", "blockers", "minors", "unchecked"}
    assert schema["additionalProperties"] is False
    assert schema["properties"]["minors"]["maxItems"] == 3
    assert schema["definitions"]["finding"]["additionalProperties"] is False
    assert (
        schema["properties"]["minors"]["items"]
        == schema["properties"]["blockers"]["items"]
    )


def test_archived_final_requires_the_schema_pinned_by_its_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.agents_ops.review_evaluation import runner_evidence

    monkeypatch.setenv("TL_RUNTIME_ROOT", str(Path(__file__).resolve().parents[3]))
    monkeypatch.setenv("TL_REPO_ROOT", str(Path(__file__).resolve().parents[3]))
    monkeypatch.setenv("TL_RUNTIME_HOME", str(tmp_path))
    review = importlib.import_module("lib.ops_review.parent_review_impl")
    archived = {
        "verdict": "major",
        "summary": "Archived review",
        "major": output()["blockers"],
    }
    record = runner_evidence(tmp_path, "gpt-6.2-sol", output=json.dumps(archived))
    schema = tmp_path / "agent-runtime/output-schema.json"
    archived_schema = b'{"required":["verdict","summary","major"]}'
    archived_digest = hashlib.sha256(archived_schema).hexdigest()
    record["contract"]["json_schema_sha256"] = archived_digest
    monkeypatch.setattr(review, "ARCHIVED_SCHEMA_DIGESTS", {archived_digest})
    monkeypatch.setattr(review, "require_matching_runtime", lambda *args: None)
    materials = {"prs": [{"number": 11, "head_sha": "a" * 40}]}
    with pytest.raises(ValueError, match="archived review schema differs"):
        review.completed_result(tmp_path, tmp_path, materials, record)
    schema.write_bytes(archived_schema)
    result = review.completed_result(tmp_path, tmp_path, materials, record)
    assert result["blockers"] == [
        {**archived["major"][0], "prs": [11], "related_prs": [12]},
    ]
    assert result["minors"] == result["unchecked"] == []


def test_legacy_status_displays_archived_order_without_digest_gate() -> None:
    parent_policy = importlib.import_module("parent.policy")
    request = {"review_run_id": "legacy", "schema_version": 1}
    history = [
        {
            "event": "review",
            "review_run_id": "legacy",
            "state": "complete",
            "request_sha256": "archived-digest",
        },
        {"event": "review", "review_run_id": "legacy", "state": "result_received"},
        {"event": "review", "review_run_id": "other", "state": "instructed"},
    ]
    before = copy.deepcopy(history)
    assert parent_policy.legacy_review_state(history, request) == "result_received"
    assert history == before
