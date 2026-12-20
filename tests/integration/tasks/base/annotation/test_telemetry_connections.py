from __future__ import annotations

import json

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.telemetry.capture import (
    capture,
    iter_responses,
    verify_report,
)
from src.tasks.base.annotation.telemetry.contracts import (
    ResponsePage,
)
from tests.support.tasks.base.annotation.telemetry_fixtures import (
    Fixture,
    usage,
)
from tests.support.tasks.base.annotation.telemetry_fixtures import fixture as fixture


def test_pages_load_one_response_and_nested_tampering_is_detected_on_recovery(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = fixture.run(*(usage(f"r-{i}") for i in range(101)))
    report = verify_report(fixture.layout, ref)
    assert len(report.pages) == 2
    page = read_document(fixture.layout, report.pages[-1], ResponsePage)
    assert len(page.entries) == 1
    # First-response traversal does not read later pages, even if one is damaged.
    later = fixture.layout.artifact_path(page.entries[0].record)
    later.write_text("tampered")
    assert next(iter_responses(fixture.layout, ref)).response_id == "r-0"
    with pytest.raises(ValueError, match="changed"):
        capture(
            fixture.layout,
            fixture.launch,
            fixture.execution,
            fixture.catalog,
            rollout=fixture.rollout,
        )
    index = fixture.layout.artifact_path(report.index_page).read_text()
    assert "data:image" not in index and "response-00101.html" in index


def test_changed_raw_rollout_cannot_replace_frozen_report(fixture: Fixture) -> None:
    fixture.run(usage("a"))
    with fixture.rollout.open("a") as handle:
        handle.write(json.dumps(usage("b")) + "\n")
    with pytest.raises(ValueError, match="input changed"):
        capture(
            fixture.layout,
            fixture.launch,
            fixture.execution,
            fixture.catalog,
            rollout=fixture.rollout,
        )
