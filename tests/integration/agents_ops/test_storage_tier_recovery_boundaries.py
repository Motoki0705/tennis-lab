"""Interrupt recovery itself, then retry it and check the daily cycle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.storage_crashes import (
    CRASH_TRACES,
    RECOVERY,
    exhaustive_boundaries,
    finish_recovery,
    payloads,
    prepare,
    run_child,
)
from tests.support.agents_ops.storage_tier import OPS

# Interrupt after moving the tree, after committing the partial-removal
# blocker, after archiving an old publication or checkpoint, and while
# publishing a repaired journal. Name both writes so a shifted trace cannot
# silently move the first interruption.
STOPS = (
    (
        "evict",
        "rename:D/data/task/v1->D/data/task/.storage-tier-trash-{id}",
        "rename:D/data/task/.storage-tier-trash-{id}->D/data/task/v1",
    ),
    (
        "evict",
        "claim:D/data/task/.storage-tier-trash-{id}/a.bin->D/data/task/.storage-tier-retained-{id}/{id}",
        "json:recovery-required:committed",
    ),
    (
        "mirror-update",
        "rename:E/data/task/.storage-tier-stage-{id}->E/data/task/v1",
        "rename:E/data/task/.storage-tier-stage-{id}->E/.storage-tier/recovered-publications/{id}",
    ),
    (
        "checkpoint-mirror",
        "rename:E/.storage-tier/checkpoint-file-history/{id}/payload/README.md->E/ckpt/README.md",
        "rename:E/ckpt/obsolete.txt->E/.storage-tier/checkpoint-file-history/{id}/removed-from-source/obsolete.txt",
    ),
    (
        "repair-removals",
        "replace:D/.storage-tier/journal-history/{id}.jsonl",
        "replace:D/.storage-tier/removals/{id}.jsonl",
    ),
)


def boundaries() -> list[Any]:
    routes = RECOVERY["routes"]
    stops = []
    for scenario, original_write, label in STOPS:
        origin = CRASH_TRACES[scenario].index(original_write)
        key = RECOVERY["mapping"][f"{scenario}/{origin}"]
        route = routes[key]
        if (route["scenario"], route["origin_index"]) != (scenario, origin):
            raise ValueError(f"unexpected recovery origin for {key}")
        stops.append((key, route["trace"].index(label)))
    if exhaustive_boundaries():
        stops = [
            (key, i)
            for key, route in routes.items()
            for i in range(len(route["trace"]))
        ]
    return [
        pytest.param(
            key,
            i,
            id=f"{routes[key]['scenario']}-{key}-{i:03}-{routes[key]['trace'][i]}",
        )
        for key, i in stops
    ]


@pytest.mark.parametrize("route_id,index", boundaries())
def test_recovery_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_id: str, index: int
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    route = RECOVERY["routes"][route_id]
    lab, unit, action = prepare(route["scenario"], tmp_path)
    code, origin_trace = run_child(
        lab, action, tmp_path / "origin.jsonl", stop=route["origin_index"]
    )
    assert code == 91, origin_trace
    assert origin_trace == CRASH_TRACES[route["scenario"]][: route["origin_index"] + 1]
    before = payloads(lab)
    output = tmp_path / "recovery-crash.jsonl"
    code, trace = run_child(
        lab, lambda: lab.engine.run("recover", [], dry_run=False), output, stop=index
    )
    assert code == 91 and not output.with_suffix(".result.json").exists(), (code, trace)
    assert trace == route["trace"][: index + 1], trace
    assert before <= payloads(lab), "interrupted recovery discarded payload"
    finish_recovery(lab, unit)
    if b"unverified stage payload must survive" in before:
        assert b"unverified stage payload must survive" in payloads(lab)
