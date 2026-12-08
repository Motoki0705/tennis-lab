"""Repair final reports are a strict protocol consumed by the pipeline."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, cast

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".agents/ops"))
repair = importlib.import_module("lib.repair_turn")


def report() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "repair_id": "ci-attempt-1",
        "pr": 42,
        "outcome": "repaired",
        "head_sha": "a" * 40,
        "summary": "Corrected the failing import and pushed the fix.",
        "verification": ["Focused tests passed. CI is pending."],
        "parent_request": None,
    }


@pytest.mark.parametrize("outcome", ["repaired", "needs_parent"])
def test_repair_report_outcomes(outcome: str) -> None:
    value = report()
    value.update(
        outcome=outcome,
        parent_request="Resolve the dependency ordering."
        if outcome == "needs_parent"
        else None,
    )
    assert (
        repair.parse_report(json.dumps(value), repair_id="ci-attempt-1", pr=42) == value
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "extra",
        "missing",
        "outcome",
        "repair_id",
        "pr",
        "bool_pr",
        "float_version",
        "sha",
        "sha_newline",
        "summary",
        "verification",
        "parent_request",
        "needs_parent",
        "prose",
        "fence",
        "duplicate",
        "nan",
    ],
)
def test_malformed_repair_report_is_an_error(mutation: str) -> None:
    value = report()
    changes: dict[str, Any] = {
        "outcome": "success",
        "repair_id": "other",
        "pr": 43,
        "bool_pr": True,
        "float_version": 1.0,
        "sha": "abc",
        "sha_newline": "a" * 40 + "\n",
        "summary": " ",
        "verification": [False],
        "parent_request": "unexpected",
        "needs_parent": "needs_parent",
    }
    if mutation == "extra":
        value["extra"] = True
    elif mutation == "missing":
        del value["verification"]
    elif mutation in changes:
        key = {
            "bool_pr": "pr",
            "float_version": "schema_version",
            "sha": "head_sha",
            "sha_newline": "head_sha",
            "needs_parent": "outcome",
        }.get(mutation, mutation)
        value[key] = changes[mutation]
    text = json.dumps(value)
    if mutation == "prose":
        text = "repaired and pushed successfully"
    elif mutation == "fence":
        text = "```json\n" + text + "\n```"
    elif mutation == "duplicate":
        text = text.replace('"pr": 42', '"pr": 42, "pr": 42')
    elif mutation == "nan":
        text = text.replace('"schema_version": 1', '"schema_version": NaN')
    with pytest.raises(ValueError, match="invalid repair final report"):
        repair.parse_report(text, repair_id="ci-attempt-1", pr=42)


def test_blocker_report_requires_a_disposition_and_successful_checks_for_each_fix() -> (
    None
):
    fixed = {
        "id": "B1",
        "status": "fixed",
        "verification": [
            {"status": "passed", "summary": "Negative input regression passed"}
        ],
    }
    objection = {
        "id": "B2",
        "status": "objected",
        "reason": "Outside the agreed input range",
    }
    report = {
        "schema_version": 2,
        "repair_id": "blocker-1",
        "pr": 42,
        "head_sha": "a" * 40,
        "responses": [fixed, objection],
        "wait": None,
    }

    def parse(value: dict[str, Any]) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            repair.parse_blocker_report(
                json.dumps(value),
                repair_id="blocker-1",
                pr=42,
                finding_ids={"B1", "B2"},
            ),
        )

    assert parse(report) == report
    waited = {
        **report,
        "responses": [],
        "wait": {"kind": "local", "job_ids": ["20261207T000000Z_0123456789ab_prepush"]},
    }
    assert parse(waited) == waited
    for invalid in (
        {**report, "responses": [fixed]},
        {**report, "responses": [fixed, {**objection, "id": "B1"}]},
        {**report, "responses": [fixed, {**objection, "id": "B3"}]},
        {**report, "responses": [fixed, {**objection, "reason": " "}]},
        {**report, "responses": [{**fixed, "verification": []}, objection]},
        {**report, "wait": waited["wait"]},
        {**waited, "wait": {"kind": "local", "job_ids": ["../fake"]}},
        {**report, "repair_id": "other-attempt"},
    ):
        with pytest.raises(ValueError, match="invalid blocker report"):
            parse(invalid)
