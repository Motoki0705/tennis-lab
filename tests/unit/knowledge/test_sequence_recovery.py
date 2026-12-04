from __future__ import annotations

import json
from argparse import Namespace
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from subprocess import run
from sys import executable
from types import SimpleNamespace
from typing import Any

import pytest

from src.utils.paths import PROJECT_ROOT
from tests.support.knowledge_runs import c23_run_imports

RUNS = PROJECT_ROOT / "knowledge/runs"
BUNDLE = RUNS / "run-i3449-sequence-error-propagation"


@pytest.fixture
def replay() -> Iterator[dict[str, Any]]:
    pytest.importorskip("sqlalchemy")
    with c23_run_imports() as bundle:
        yield run_path(str(bundle / "replay_conditions.py"))


def test_replay_trims_and_records_rss_after_each_completed_condition(
    replay: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    execute = replay["replay"]
    cases = tuple(replay["Condition"]("E4", 5, seed) for seed in (43, 44))
    readings = iter(
        ((2000, 1300, 700), (1500, 800, 700), (2100, 1350, 750), (2100, 1350, 750))
    )
    trim_results = iter((True, False))
    calls: list[str | tuple[str, int]] = []

    def run_condition(
        _engine, _owner, case, _inputs, _players, _identities, _head, directory, _controls,
        **_kwargs,
    ):
        directory.mkdir()
        (directory / "condition.json").write_text("{}", encoding="ascii")
        calls.append(case.label)
        return {"observation_sha256": "a" * 64}

    def read_status(**_kwargs: Any) -> str:
        rss, anon, file = next(readings)
        calls.append(("rss", rss))
        return (
            f"VmHWM:\t3800 kB\nVmRSS:\t{rss} kB\n"
            f"RssAnon:\t{anon} kB\nRssFile:\t{file} kB\n"
        )

    def trim() -> bool:
        calls.append("trim")
        return next(trim_results)

    replacements = {
        "subprocess": SimpleNamespace(
            check_output=lambda *a, **kw: "d" * 40, run=lambda *a, **kw: None
        ),
        "analytics_engine": lambda: SimpleNamespace(dispose=lambda: None),
        "development_conditions": lambda: cases,
        "database_space": lambda *_: {},
        "check_space": lambda *_: None,
        "open_scope": lambda _: 1,
        "open_observations": lambda _: SimpleNamespace(original=object()),
        "load_player_windows": lambda *_: object(),
        "read_identity_inputs": lambda *_: object(),
        "prepare_condition": lambda *_: object(),
        "run_condition": run_condition,
        "_PROCESS_STATUS": SimpleNamespace(read_text=read_status),
        "release_unused_heap": trim,
    }
    for name, replacement in replacements.items():
        monkeypatch.setitem(execute.__globals__, name, replacement)
    output = tmp_path / "replay"
    execute(
        Namespace(
            phase="development", prior_wall_seconds=0, retained_db_bytes=0,
            output=output, meiji=tmp_path, players=tmp_path, compose_project="test",
        )
    )

    assert calls == [
        "E4-5-s43",
        ("rss", 2000),
        "trim",
        ("rss", 1500),
        "E4-5-s44",
        ("rss", 2100),
        "trim",
        ("rss", 2100),
    ]
    recorded = json.loads((output / "replay.json").read_bytes())
    [first, second] = [row["memory"] for row in recorded["conditions"]]
    assert first == {
        "before_trim_kib": {"VmRSS": 2000, "RssAnon": 1300, "RssFile": 700},
        "after_trim_kib": {"VmRSS": 1500, "RssAnon": 800, "RssFile": 700},
        "trimmed": True,
    }
    assert second == {
        "before_trim_kib": {"VmRSS": 2100, "RssAnon": 1350, "RssFile": 750},
        "after_trim_kib": {"VmRSS": 2100, "RssAnon": 1350, "RssFile": 750},
        "trimmed": False,
    }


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
