"""Broad-review output validation and read-only compatibility for old records."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
sys.path.insert(0, str(OPS))
policy = importlib.import_module("lib.ops_review.parent_review_policy")
marker, parse_output, records = policy.marker, policy.parse_output, policy.records


def finding() -> dict:
    return {
        "prs": [11, 12],
        "title": "Incorrect result",
        "detail": "File:1 shows the cause",
    }


def output() -> dict:
    return {
        "summary": "Fix required",
        "blockers": [
            {
                **finding(),
                "trigger": "A change is accepted after updating the target HEAD",
                "failure": "Acceptance succeeds silently with stale verification",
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
        value["minors"] = [{**finding(), "prs": [13]}]
    elif mutation == "too_many_minors":
        value["minors"] = [finding()] * 4
    elif mutation == "empty_unchecked":
        value["unchecked"] = [" "]
    elif mutation == "unchecked_is_list":
        value["unchecked"] = "Tests were unavailable"
    with pytest.raises(ValueError):
        parse_output(json.dumps(value), [11, 12])


@pytest.mark.parametrize("field", ["trigger", "failure"])
def test_blocker_evidence_is_required(field: str) -> None:
    value = output()
    value["blockers"][0][field] = " "
    with pytest.raises(ValueError, match=field):
        parse_output(json.dumps(value), [11, 12])
    del value["blockers"][0][field]
    with pytest.raises(ValueError, match=field):
        parse_output(json.dumps(value), [11, 12])


def test_output_keeps_minor_and_unchecked_items_and_rejects_duplicate_keys() -> None:
    assert parse_output(json.dumps(output()), [11, 12]) == output()
    value = {
        **output(),
        "blockers": [],
        "minors": [finding()] * 3,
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
    original = value["blockers"][0] if field == "blockers" else finding()
    value[field] = [{**original, "prs": [13, 12, 15, 13, 11, 15]}]
    parsed = parse_output(json.dumps(value), [11, 12])[field][0]
    assert parsed == {
        **original,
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


def test_runner_schema_matches_the_review_fields_and_minor_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(OPS / "lib"))
    validator = importlib.import_module("lib.agent_output").OutputSchema(
        OPS / "review/result_schema.json", agent="codex"
    )
    schema = validator.validator.schema
    assert set(schema["required"]) == {"summary", "blockers", "minors", "unchecked"}
    assert schema["additionalProperties"] is False
    assert schema["properties"]["minors"]["maxItems"] == 3
    assert schema["definitions"]["finding"]["additionalProperties"] is False
    value = {**output(), "minors": [finding()]}
    validator.validate(value)
    for field in ("trigger", "failure"):
        incomplete = copy.deepcopy(value)
        del incomplete["blockers"][0][field]
        with pytest.raises(ValueError, match=field):
            validator.validate(incomplete)


def test_formal_prompt_includes_the_severity_and_evidence_contract() -> None:
    build_prompt = importlib.import_module(
        "lib.ops_review.review_workspace"
    ).build_prompt
    prompt = build_prompt(
        {"parent_issue": 1, "review_run_id": "test", "prs": [{"number": 11}]},
        {},
        {},
        (OPS / "review/prompt_template.md").read_text(),
    )
    assert "### 標準の経路" in prompt and "### 障害が重なったときの分類" in prompt
    assert "$findings" not in prompt
    assert "`trigger`" in prompt and "`failure`" in prompt


def test_review_readme_output_example_matches_the_parser() -> None:
    doc = (OPS / "review/README.md").read_text()
    section = doc.split("## 正式レビュー結果", 1)[1].split("## ", 1)[0]
    example = section.split("```json\n", 1)[1].split("```", 1)[0]
    (blocker,) = parse_output(example, [1250])["blockers"]
    assert blocker["trigger"] and blocker["failure"]


@pytest.mark.parametrize("archived_verdict", [True, False])
def test_archived_final_requires_the_schema_pinned_by_its_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archived_verdict: bool
) -> None:
    from tests.support.agents_ops.review_evaluation import runner_evidence

    monkeypatch.setenv("TL_RUNTIME_ROOT", str(Path(__file__).resolve().parents[3]))
    monkeypatch.setenv("TL_REPO_ROOT", str(Path(__file__).resolve().parents[3]))
    monkeypatch.setenv("TL_RUNTIME_HOME", str(tmp_path))
    review = importlib.import_module("lib.ops_review.parent_review_impl")
    archived = {
        "verdict": "major",
        "summary": "Archived review",
        "major": [finding()],
    }
    if not archived_verdict:
        archived = {**output(), "blockers": [finding()]}
    record = runner_evidence(tmp_path, "gpt-6.2-sol", output=json.dumps(archived))
    schema = tmp_path / "agent-runtime/output-schema.json"
    archived_schema = b'{"required":["verdict","summary","major"]}'
    archived_digest = hashlib.sha256(archived_schema).hexdigest()
    record["contract"]["json_schema_sha256"] = archived_digest
    if archived_verdict:
        monkeypatch.setattr(review, "ARCHIVED_SCHEMA_DIGESTS", {archived_digest})
    else:
        monkeypatch.setattr(review, "LEGACY_BLOCKER_SCHEMA_DIGEST", archived_digest)
        monkeypatch.setattr(policy, "LEGACY_BLOCKER_SCHEMA_DIGEST", archived_digest)
    monkeypatch.setattr(review, "require_matching_runtime", lambda *args: None)
    materials = {"prs": [{"number": 11, "head_sha": "a" * 40}]}
    with pytest.raises(ValueError, match="archived review schema differs"):
        review.completed_result(tmp_path, tmp_path, materials, record)
    schema.write_bytes(archived_schema)
    result = review.completed_result(tmp_path, tmp_path, materials, record)
    assert result["blockers"] == [
        {**finding(), "prs": [11], "related_prs": [12]},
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
