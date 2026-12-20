from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.tasks.annotation.storage_comparison import open_store
from src.tasks.base.annotation.artifacts import read_document, write_document
from src.tasks.base.annotation.storage.comparison.contracts import (
    CapturedStore,
)
from src.tasks.base.annotation.storage.comparison.engine import (
    ConvertedRecords,
    compare,
)
from tests.support.tasks.storage_comparison import Fixture, hashes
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


@pytest.mark.parametrize("limit,value,pattern", [
    ("maximum_entries", 1, "entry budget"),
    ("maximum_source_bytes", 1, "byte limit"),
    ("maximum_frames", 1, "frame count"),
    ("maximum_pixels_per_frame", 1, "pixel limit"),
])
def test_inspection_and_comparison_are_bounded(fixture: Fixture, limit: str, value: int, pattern: str) -> None:
    limits = fixture.request.limits.model_copy(update={limit: value})
    with pytest.raises(ValueError, match=pattern):
        fixture.run(limits=limits)
    assert not (fixture.output() / "policies").exists()


@pytest.mark.parametrize("rows", [(0, 0), (3,)])
def test_read_sample_cannot_duplicate_or_escape_input(fixture: Fixture, rows: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="rows must be unique"):
        fixture.run(rows=rows)
    assert not fixture.output().exists()


def test_write_budget_preserves_failed_attempt_and_requires_fresh_owner(fixture: Fixture) -> None:
    before = hashes(fixture.root)
    with pytest.raises(ValueError, match="write budget"):
        fixture.run(maximum_written_bytes=1)
    assert fixture.output().is_dir() and hashes(fixture.root) == before
    retry = write_document(fixture.layout, fixture.layout.path("campaigns", "inputs", "retry.json"), fixture.request)
    with pytest.raises(FileExistsError):
        compare(fixture.layout, retry, fixture.output(), open_store)
    assert len(fixture.run("fresh").policies) == 12


@pytest.mark.parametrize("fault", ["labels", "rgb"])
def test_conversion_never_accepts_changed_teachers_or_channel_order(fixture: Fixture, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    if fault == "labels":
        monkeypatch.setattr(ConvertedRecords, "labels", lambda self, row: {})
    else:
        original = ConvertedRecords.rgb
        monkeypatch.setattr(ConvertedRecords, "rgb", lambda self, row: original(self, row)[:, :, ::-1])
    with pytest.raises(ValueError, match="teachers|RGB differs"):
        fixture.run()


def test_cache_corruption_is_an_error_without_decode_fallback(fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    original = np.load

    def load(path: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(path, *args, **kwargs)
        if str(path).endswith(".npy"):
            result[0, 0, 0] ^= 1
        return result

    monkeypatch.setattr(np, "load", load)
    with pytest.raises(ValueError, match="cache or decoded RGB differs"):
        fixture.run()


def test_unsupported_hardlink_is_not_silently_replaced_by_copy(fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    def reject(*args: Any, **kwargs: Any) -> None:
        raise OSError("fixture cannot link")

    monkeypatch.setattr(os, "link", reject)
    with pytest.raises(OSError, match="cannot link"):
        fixture.run()


def test_captured_reference_cannot_mark_metadata_as_shared_shard(fixture: Fixture) -> None:
    captured = read_document(fixture.layout, fixture.captured, CapturedStore)
    forged = captured.model_copy(update={"files": tuple(f.model_copy(update={"shared_shard": True}) for f in captured.files)})
    forged_ref = write_document(fixture.layout, fixture.layout.path("campaigns", "inputs", "forged.json"), forged)
    with pytest.raises(ValueError, match="shard sharing"):
        fixture.run(source=forged_ref)


def test_output_owner_cannot_redirect_into_another_directory(fixture: Fixture) -> None:
    outside = fixture.layout.repository / "unowned"
    outside.mkdir()
    output = fixture.output()
    output.parent.parent.mkdir(parents=True)
    output.parent.symlink_to(outside, target_is_directory=True)
    request = write_document(fixture.layout, fixture.layout.path("campaigns", "inputs", "redirect.json"), fixture.request)
    with pytest.raises(ValueError, match="symlinks"):
        compare(fixture.layout, request, output, open_store)
    assert not list(outside.iterdir())


def test_operations_require_stage_owner_and_reuse_completed_receipts(fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tasks.annotation.contracts import (
        CompareStorageOperation,
        InspectStorageOperation,
        OperationInput,
        OperationReceipt,
    )
    from src.tasks.annotation.operations import execute
    from tests.support.tasks.ball_detection.annotation import Environment

    env = Environment(fixture.layout.root)
    inspect = OperationInput(plan=env.plan_ref, operation=InspectStorageOperation(specification=fixture.specification, limits=fixture.request.limits))
    inspect_ref = write_document(fixture.layout, fixture.layout.path("campaigns", env.plan.campaign_id, "jobs", "inspect", "operation.json"), inspect)
    with pytest.raises(ValueError, match="resource-accounted stage"):
        execute(fixture.layout, inspect_ref)
    monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", inspect_ref.digest)
    receipt = read_document(fixture.layout, execute(fixture.layout, inspect_ref), OperationReceipt)
    request = write_document(fixture.layout, fixture.layout.path("campaigns", "inputs", "operation-comparison.json"), fixture.request.model_copy(update={"source": receipt.results[0]}))
    operation = OperationInput(plan=env.plan_ref, operation=CompareStorageOperation(request=request))
    op_ref = write_document(fixture.layout, fixture.layout.path("campaigns", env.plan.campaign_id, "jobs", "compare", "operation.json"), operation)
    monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", op_ref.digest)
    complete = execute(fixture.layout, op_ref)
    assert read_document(fixture.layout, complete, OperationReceipt).status == "complete"
    assert execute(fixture.layout, op_ref) == complete
