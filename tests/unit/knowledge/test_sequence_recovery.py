from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from subprocess import run
from sys import executable
from typing import Any

import pytest

from src.utils.paths import PROJECT_ROOT

RUNS = PROJECT_ROOT / "knowledge/runs"
BUNDLE = RUNS / "run-i3449-sequence-error-propagation"


@pytest.fixture
def replay(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    pytest.importorskip("sqlalchemy")
    for name in (
        "run-meiji-v6-error-propagation-pilot",
        "run-meiji-v6-error-propagation",
        BUNDLE.name,
    ):
        monkeypatch.syspath_prepend(str(RUNS / name))
    return run_path(str(BUNDLE / "replay_conditions.py"))


def test_recovery_reads_only_the_approved_missing_condition(
    replay: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bundles = tmp_path / "knowledge"
    bundles.mkdir()
    stopped = tmp_path / "stopped"
    case = stopped / "E4-5-s44"
    case.mkdir(parents=True)
    (stopped / "replay.json").write_bytes(
        (BUNDLE / "development-stopped-replay.json").read_bytes()
    )
    (case / "condition.json").write_bytes(
        (BUNDLE / "development-stopped-condition.json").read_bytes()
    )
    edit_file = case / "edits.json"
    edit_file.write_text("{}", encoding="utf-8")
    audit = json.loads((BUNDLE / "development-stopped-audit.json").read_bytes())
    audit["artifacts_sha256"]["E4-5-s44/edits.json"] = sha256(
        edit_file.read_bytes()
    ).hexdigest()
    (bundles / "development-stopped-audit.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    read_recovery = replay["read_recovery"]
    monkeypatch.setitem(read_recovery.__globals__, "RUN", bundles)

    cases = replay["development_conditions"]()
    selected, pins = read_recovery(stopped, cases)
    assert selected.label == "E4-5-s44"
    assert pins["edits_sha256"] == sha256(b"{}").hexdigest()
    edit_file.write_text('{"other": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 differs from the registered input"):
        read_recovery(stopped, cases)


@pytest.mark.parametrize(
    "changed",
    [
        "edits_sha256",
        "observation_sha256",
        "observation_contents_sha256",
        "player_evidence_sha256",
    ],
)
def test_mismatched_recovery_input_stops_before_dp(
    replay: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    changed: str,
) -> None:
    execute = replay["run_condition"]
    monkeypatch.setitem(
        execute.__globals__, "observation_fingerprint", lambda _: {"observed": True}
    )
    monkeypatch.setitem(
        execute.__globals__, "project_windows", lambda *_: (None, "a" * 64)
    )
    monkeypatch.setitem(
        execute.__globals__,
        "project_sequence",
        lambda *_, **__: pytest.fail("Started DP with a mismatched input"),
    )
    pins = {
        "edits_sha256": sha256(b"{}").hexdigest(),
        "observation_sha256": "b" * 64,
        "observation_contents_sha256": sha256(b'{"observed":true}').hexdigest(),
        "player_evidence_sha256": "a" * 64,
    }
    pins[changed] = "c" * 64
    with pytest.raises(ValueError, match=changed):
        execute(
            None,
            1,
            replay["Condition"]("E4", 5, 44),
            replay["ConditionInputs"](None, {}, {}, "b" * 64),
            None,
            None,
            "d" * 40,
            tmp_path / "retry",
            None,
            recovery_pins=pins,
        )


@pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(), reason="Linux VmHWM accounting"
)
def test_dp_phase_rss_preserves_the_pre_dp_budget() -> None:
    script = """
import json
from mmap import mmap

import execution

allocation = 32 * 1024**2
with mmap(-1, allocation) as pages:
    pages.write(b'x' * allocation)
budget = execution.DPBudget(measure_phase_rss=True)
budget.check_layer(8, 8)
receipt = budget.receipt()
execution.DP_LIMIT_RSS_KIB = receipt['dp_peak_rss_kib'] + 512
try:
    budget.check_layer(21, 12)
except RuntimeError as error:
    assert str(error).startswith('DP budget exceeded:')
    assert budget.receipt()['last_checked_layer'] == 1
else:
    raise AssertionError('The process peak before the DP no longer counts')
print(json.dumps(receipt))
"""
    result = run(
        [executable, "-c", script],
        cwd=BUNDLE,
        check=True,
        capture_output=True,
        text=True,
    )
    receipt = json.loads(result.stdout)
    assert (
        receipt["dp_peak_rss_kib"]
        < receipt["pre_dp_peak_rss_kib"]
        <= receipt["peak_rss_kib"]
    )
    assert (receipt["last_checked_layer"], receipt["arcs"], receipt["states"]) == (
        0,
        8,
        8,
    )
