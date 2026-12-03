"""Check that execution provenance leaves the C21 content comparison intact."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from typing import Any

import pytest

from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.score_candidates import CandidateStep
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    ClipPrediction,
    LocalPoint,
    MatchPrediction,
    ObservedServe,
    SequenceEdge,
    SequenceState,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_match import MatchState
from src.utils.tennis_scoring import ScoreCount, ScorePosition
from src.utils.tennis_service import ServiceState


def test_c21_parity_filters_generation_before_comparing_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = PROJECT_ROOT / "knowledge/runs/run-i3449-sequence-error-propagation"
    monkeypatch.syspath_prepend(str(run))
    different_sections = run_path(str(run / "control_parity.py"))[
        "c21_different_sections"
    ]
    fixed: dict[str, Any] = {
        "generation": "fixed-head",
        "manual_supplement_sha256": None,
        "metric_snapshots": [
            {
                "numerator": 7,
                "denominator": 11,
                "filters": {
                    "generation": "fixed-head",
                    "confirmation_evidence": {"terminal_event_id": 13},
                },
            }
        ],
    }
    current = deepcopy(fixed)
    current["generation"] = "current-head"
    cell = current["metric_snapshots"][0]
    cell["filters"]["generation"] = "current-head"
    assert different_sections(fixed, current) == []

    cell["filters"]["confirmation_evidence"]["terminal_event_id"] = 19
    del current["manual_supplement_sha256"]
    assert different_sections(fixed, current) == [
        "manual_supplement_sha256",
        "metric_snapshots",
    ]


def test_restore_c15_preserves_service_facts_and_candidate_state_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = PROJECT_ROOT / "knowledge/runs/run-i3449-sequence-error-propagation"
    monkeypatch.syspath_prepend(str(run))
    script = run_path(str(run / "resume_c15.py"))
    before = MatchState(
        ScorePosition(ScoreCount(games=(2, 1), points=(2, 0)), "B"),
        -1,
        (1, 0),
        3,
        ServiceState(2, 1, True),
        "left",
    )
    after = replace(
        before,
        position=ScorePosition(ScoreCount(games=(2, 1), points=(2, 1)), "B"),
        point_phase=4,
        service=ServiceState(),
    )
    edge = SequenceEdge(
        SequenceState(before, -1), SequenceState(after, -1), "A", "B", False
    )
    serve = ServeAttempt(2, 1, "in", None, "serve", "bounce")
    point = LocalPoint(
        5,
        40,
        PointOutcome(
            winner_side=-1,
            evidence_event_ids=("serve", "bounce", "return"),
            serve_attempts=(serve,),
        ),
        (ObservedServe(7, 1, "left", serve, 1),),
        -1,
    )
    prediction = MatchPrediction(
        (
            ClipPrediction("train", (point,), (CandidateStep((edge,)),), (1,)),
            ClipPrediction(
                "later", (), (CandidateStep(hold_reason="score_chain_interrupted"),)
            ),
        )
    )

    restored = script["restore_prediction"](script["_baseline_bytes"](prediction))
    assert restored == prediction
    assert {item.before for item in restored.clips[0].steps[0].transitions} == {
        edge.before
    }


def test_c15_continuation_checks_the_approved_receipt_pin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run = PROJECT_ROOT / "knowledge/runs/run-i3449-sequence-error-propagation"
    monkeypatch.syspath_prepend(str(run))
    read_receipt = run_path(str(run / "resume_c15.py"))["read_approved_control_receipt"]
    original = b'{"status":"failed","different_sections":["generation"]}\n'
    monkeypatch.setitem(
        read_receipt.__globals__,
        "APPROVED_CONTROL_RECEIPT_SHA256",
        sha256(original).hexdigest(),
    )
    receipt = tmp_path / "parity.json"
    receipt.write_bytes(original)
    sibling = tmp_path / "c18-sql-audit.json"
    sibling.write_bytes(b'{"mismatches":{}}\n')
    assert read_receipt(tmp_path)["different_sections"] == ["generation"]

    receipt.write_bytes(sibling.read_bytes())
    with pytest.raises(ValueError, match="SHA-256 differs from the registered input"):
        read_receipt(tmp_path)
