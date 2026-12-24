"""Verify all persistence traces and interrupt selected operations before recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.support.agents_ops.storage_crashes import (
    CRASH_TRACES,
    RECOVERY,
    SCENARIOS,
    exhaustive_boundaries,
    finish_recovery,
    payloads,
    prepare,
    run_child,
)
from tests.support.agents_ops.storage_tier import OPS

# Select durable state transitions by label. A renamed or missing step must fail
# collection, even when only the representative set is requested.
STOPS = (
    ("mirror-new", "write:stream-1:E/data/task/.storage-tier-stage-{id}/a.bin"),
    ("mirror-update", "rename:E/data/task/.storage-tier-stage-{id}->E/data/task/v1"),
    ("mirror-hardlinks", "append:removals:claimed:a.bin"),
    ("hydrate", "rename:D/data/task/.storage-tier-hydrate-{id}->D/data/task/v1"),
    ("discard-hydrate", "append:removals:claimed:a.bin"),
    ("partial-mirror", "append:audit:stage_preserved"),
    ("cycle-links", "json:manifests:committed"),
    ("index-legacy", "json:legacy-manifests:committed"),
    (
        "checkpoint-hardlinks",
        "json:checkpoint-file-operations:publishing/published=1/archived=0",
    ),
    ("evict", "rename:D/data/task/v1->D/data/task/.storage-tier-trash-{id}"),
    ("evict-hardlinks", "append:removals:claimed:a.bin"),
    ("evict", "unlink:D/data/task/.storage-tier-retained-{id}/{id}"),
    ("evict", "json:transactions:complete"),
    ("orphan-recovery", "append:audit:recovery_incomplete"),
    ("repair-audit", "json:journal-repairs:prepared"),
)


def boundaries() -> list:
    stops = [
        (scenario, CRASH_TRACES[scenario].index(label)) for scenario, label in STOPS
    ]
    if exhaustive_boundaries():
        stops = [
            (scenario, i)
            for scenario in SCENARIOS
            for i in range(len(CRASH_TRACES[scenario]))
        ]
    return [
        pytest.param(scenario, i, id=f"{scenario}-{i:03}-{CRASH_TRACES[scenario][i]}")
        for scenario, i in stops
    ]


@pytest.mark.parametrize("scenario,index", boundaries())
def test_persistence_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, index: int
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    lab, unit, action = prepare(scenario, tmp_path)
    output = tmp_path / "crash.jsonl"
    code, trace = run_child(lab, action, output, stop=index)
    assert code == 91 and not output.with_suffix(".result.json").exists(), (code, trace)
    assert trace == CRASH_TRACES[scenario][: index + 1], trace
    temporaries = {p: p.read_bytes() for p in lab.config.state.rglob("*.tmp")}
    before = payloads(lab)
    recovery_output = tmp_path / "recovery.jsonl"
    code, recovery_trace = run_child(
        lab, lambda: lab.engine.run("recover", [], dry_run=False), recovery_output
    )
    route = RECOVERY["routes"][RECOVERY["mapping"][f"{scenario}/{index}"]]
    expected_code = 1 if scenario == "orphan-recovery" else 0
    assert code == 0 and recovery_trace == route["trace"], recovery_trace
    assert (
        json.loads(recovery_output.with_suffix(".result.json").read_text())[0]
        == expected_code
    )
    assert before <= payloads(lab)
    finish_recovery(lab, unit)
    if b"unverified stage payload must survive" in before:
        assert b"unverified stage payload must survive" in payloads(lab)
    assert all(
        p.exists() and p.read_bytes() == value for p, value in temporaries.items()
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_persistence_trace_has_no_uncovered_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    lab, _, action = prepare(scenario, tmp_path)
    output = tmp_path / "trace.jsonl"
    code, trace = run_child(lab, action, output)
    assert code == 0 and trace == CRASH_TRACES[scenario], trace
    # Even unsampled stops must still have a recovery route for this operation.
    for index in range(len(trace)):
        key = RECOVERY["mapping"][f"{scenario}/{index}"]
        route = RECOVERY["routes"][key]
        assert route["scenario"] == scenario
        assert RECOVERY["mapping"][f"{scenario}/{route['origin_index']}"] == key
    outcome = json.loads(output.with_suffix(".result.json").read_text())
    expected = (
        1
        if scenario.startswith(("discard-", "partial-"))
        or scenario == "orphan-recovery"
        else 0
    )
    assert outcome[0] == expected, outcome


@pytest.mark.parametrize("conflict", ["replaced-quarantine", "successor"])
def test_recovery_preserves_conflicting_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conflict: str
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    lab, unit, evict = prepare("evict", tmp_path)
    # The second prepared record pins the identity actually moved by rename.
    code, trace = run_child(
        lab,
        evict,
        tmp_path / "evict.jsonl",
        stop_when=lambda label: label.startswith(
            "mkdir:D/data/task/.storage-tier-retained-"
        ),
    )
    assert code == 91, trace
    (record,) = (lab.config.state / "transactions").glob("*.json")
    evidence = record.read_bytes()
    source = lab.config.repo / unit.path
    trash = lab.config.repo / json.loads(evidence)["quarantine"]
    if conflict == "replaced-quarantine":
        saved = trash.rename(tmp_path / "original")
        trash.mkdir()
        (trash / "foreign.bin").write_bytes(b"another owner")
        with pytest.raises(
            lab.filesystem.StorageError, match="quarantine identity changed"
        ):
            lab.engine.run("recover", [], dry_run=False)
        assert (trash / "foreign.bin").read_bytes() == b"another owner"
        assert not source.exists()
        trash.rename(tmp_path / "foreign")
        saved.rename(trash)
    else:
        source.mkdir()
        successor = source.stat()
        with pytest.raises(FileExistsError):
            lab.engine.run("recover", [], dry_run=False)
        assert source.stat().st_ino == successor.st_ino
        source.rename(tmp_path / "successor")
    assert record.read_bytes() == evidence
    assert (trash / "a.bin").read_bytes() == b"apple\n"
    finish_recovery(lab, unit)
