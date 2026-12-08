"""The single mapping between point outcome GT labels and analytics values.

This module has no heavy imports so the store schema can use its vocabularies.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, get_args

from src.tennis_scene.analytics.metrics import TerminalCause

GT_SCHEMA = "tennis_point_outcome_gt"
GT_VERSION = 1
GT_VERSIONS = (GT_VERSION, 2)
# Raw-byte SHA-256 of the frozen Meiji v1 reference (run-i2753-terminal-cause-gt).
TERMINAL_GT_SHA256 = "6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02"
TERMINAL_GT_V2_SHA256 = "897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654"
MEIJI_SERVE_OBSERVATIONS_SHA256 = "95e39faefa2e6b18fde183207805982e4cede751216139303ddc4848dbb177b1"


class ServeEvidenceBasis(StrEnum):
    RETURNED = "returned_after_bounce"
    ACE = "visual_ace"
    VISUAL = "selected_visual_observation"
    REVIEWED = "human_review_correction"
    UNKNOWN = "unknown"

GroundTruthSource = Literal["ai_draft", "human_reviewed", "human_corrected"]
GroundTruthConfidence = Literal["high", "medium", "low"]
ServeResult = Literal["in", "fault", "let", "unknown"]
GtFaultCause = Literal["net", "long", "wide", "long_wide", "other"]
StoredFaultCause = Literal["net_fault", "out_long", "out_wide", "out_both", "other"]

GT_SOURCE_KINDS: tuple[GroundTruthSource, ...] = get_args(GroundTruthSource)
GT_CONFIDENCES: tuple[GroundTruthConfidence, ...] = get_args(GroundTruthConfidence)
CONFIDENCE_RANK: Mapping[GroundTruthConfidence, int] = MappingProxyType(
    {"low": 0, "medium": 1, "high": 2}
)
GT_SERVE_RESULTS: tuple[ServeResult, ...] = get_args(ServeResult)
STORED_FAULT_CAUSES: tuple[StoredFaultCause, ...] = get_args(StoredFaultCause)

# The GT protocol and the store share terminal cause codes. The table is still
# explicit so that a protocol change cannot reach statistics without review.
GT_TERMINAL_CAUSES: Mapping[TerminalCause, TerminalCause] = MappingProxyType(
    {cause: cause for cause in get_args(TerminalCause)}
)
# Serve faults use the S3 and statistics names. GT ``long`` and ``wide`` refer to
# the diagonal service box, as do the statistics' out subtypes for serves.
GT_FAULT_CAUSES: Mapping[GtFaultCause, StoredFaultCause] = MappingProxyType(
    {
        "net": "net_fault",
        "long": "out_long",
        "wide": "out_wide",
        "long_wide": "out_both",
        "other": "other",
    }
)
if set(GT_FAULT_CAUSES) != set(get_args(GtFaultCause)) or set(
    GT_FAULT_CAUSES.values()
) != set(STORED_FAULT_CAUSES):
    raise RuntimeError("Outcome GT fault vocabulary is incomplete")
