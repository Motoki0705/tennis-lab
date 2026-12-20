from __future__ import annotations

from typing import Any

import pytest

from src.tasks.base.annotation.artifacts import read_document, write_document
from tests.support.tasks.storage_comparison import Fixture
from tests.support.tasks.storage_comparison import fixture as fixture


@pytest.mark.parametrize("interrupt", [False, True])
def test_policy_choice_retains_measured_inputs_and_explicit_reader_evidence(fixture: Fixture, monkeypatch: pytest.MonkeyPatch, interrupt: bool) -> None:
    from src.tasks.base.annotation.storage import StorageCatalog
    from src.tasks.base.annotation.storage.comparison.decisions import (
        PolicyChoice,
        PolicyDecision,
        record_decision,
    )

    report = fixture.run()
    report_ref = write_document(fixture.layout, fixture.output() / "report.json", report)
    choice = PolicyDecision(
        decision_id="synthetic-reader-choice", report=report_ref,
        selected=PolicyChoice(format="native", shards="share", cache="shared_rgb"),
        reason="Measured equal JPEG/teacher bytes and shared inode/cache accounting",
        usage_scope="Synthetic two-attempt reader fixture only; no production policy change",
        retention_reason="Keep original JPEG shards and regenerate RGB after its explicit TTL",
        reader_compatibility=(fixture.specification,),
    )
    if interrupt:
        with monkeypatch.context() as patch:
            def interrupted(*args, **kwargs):
                raise RuntimeError("decision saved before protection")

            patch.setattr(StorageCatalog, "protect", interrupted)
            with pytest.raises(RuntimeError, match="before protection"):
                record_decision(fixture.layout, choice)
    saved = record_decision(fixture.layout, choice)
    assert read_document(fixture.layout, saved, PolicyDecision) == choice
    assert record_decision(fixture.layout, choice) == saved
    snapshot = StorageCatalog(fixture.layout).snapshot()
    assert len(snapshot.protections) == 1
    protected = snapshot.protections[0].references
    assert {saved, report_ref, report.request, fixture.specification, fixture.captured} <= set(protected)
    with pytest.raises(ValueError, match="different content"):
        record_decision(fixture.layout, choice.model_copy(update={"reason": "silently change the decision"}))
    with pytest.raises(ValueError, match="explicit reasons"):
        record_decision(fixture.layout, choice.model_copy(update={"reason": " "}))


def test_policy_choice_rejects_unmeasured_policy_and_changed_evidence(fixture: Fixture) -> None:
    from src.tasks.base.annotation.storage.comparison.decisions import (
        PolicyChoice,
        PolicyDecision,
        record_decision,
    )

    report = fixture.run()
    reduced = report.model_copy(update={"policies": (report.policies[0],)})
    reference = write_document(fixture.layout, fixture.output() / "reduced.json", reduced)
    other = report.policies[-1]
    choice = PolicyDecision(
        decision_id="choice", report=reference,
        selected=PolicyChoice(format=other.format, shards=other.shards, cache=other.cache),
        reason="explicit selection", usage_scope="synthetic only", retention_reason="keep source",
        reader_compatibility=(fixture.specification,),
    )
    with pytest.raises(ValueError, match="not measured"):
        record_decision(fixture.layout, choice)
    fixture.layout.artifact_path(reference).write_bytes(b"changed report")
    with pytest.raises(ValueError, match="missing or size changed|hash changed"):
        record_decision(fixture.layout, choice)


@pytest.mark.parametrize("fault", ["bytes", "new_file", "symlink"])
def test_source_changes_fail_before_any_output(fixture: Fixture, fault: str) -> None:
    if fault == "bytes":
        path = next((fixture.root / "shards").glob("*.bin"))
        original = path.read_bytes()
        path.write_bytes(original[:-1] + b"x")
    elif fault == "new_file":
        (fixture.root / "unexpected.txt").write_text("another writer")
    else:
        (fixture.root / "external").symlink_to(fixture.layout.repository)
    with pytest.raises(ValueError, match="hash changed|file set changed|symlinks"):
        fixture.run()
    assert not fixture.output().exists()


def test_unsupported_hardlink_is_not_silently_replaced_by_copy(fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    def reject(*args: Any, **kwargs: Any) -> None:
        raise OSError("fixture cannot link")

    monkeypatch.setattr(os, "link", reject)
    with pytest.raises(OSError, match="cannot link"):
        fixture.run()
