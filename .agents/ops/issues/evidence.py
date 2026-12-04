"""Recognize non-work containers even when reopened or mislabelled."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .format import PROPOSAL_LABEL

EVIDENCE_LABEL = "parent-evidence"
EVIDENCE_PREFIX = "<!-- parent-evidence:v1 "
FEEDBACK_LABEL = "parent-feedback"
FEEDBACK_PREFIX = "<!-- parent-feedback:v1 "


def _container(issue: Mapping[str, Any], label: str, marker: str) -> bool:
    labels = {
        label if isinstance(label, str) else label["name"]
        for label in issue.get("labels", ())
    }
    body = issue.get("body")
    return label in labels or (isinstance(body, str) and body.startswith(marker))


def is_evidence_issue(issue: Mapping[str, Any]) -> bool:
    return _container(issue, EVIDENCE_LABEL, "<!-- parent-evidence:")


def is_feedback_issue(issue: Mapping[str, Any]) -> bool:
    return _container(issue, FEEDBACK_LABEL, "<!-- parent-feedback:")


def is_proposal_issue(issue: Mapping[str, Any]) -> bool:
    return _container(issue, PROPOSAL_LABEL, "<!-- parent-improvement-proposal:")


def is_non_work_issue(issue: Mapping[str, Any]) -> bool:
    return (
        is_evidence_issue(issue) or is_feedback_issue(issue) or is_proposal_issue(issue)
    )


def require_work_issue(
    issue: Mapping[str, Any], *, allow_proposal: bool = False
) -> None:
    if is_evidence_issue(issue):
        raise ValueError("parent evidence issue cannot be used as a work issue")
    if is_feedback_issue(issue):
        raise ValueError("parent feedback issue cannot be used as a work issue")

    if not allow_proposal and is_proposal_issue(issue):
        raise ValueError("improvement proposal cannot be used as a work issue")
