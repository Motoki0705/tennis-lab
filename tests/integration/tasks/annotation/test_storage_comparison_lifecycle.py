from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.tasks.annotation.storage_comparison import open_store
from src.tasks.base.annotation.artifacts import read_document, write_document
from src.tasks.base.annotation.storage.comparison.engine import (
    ConvertedRecords,
    compare,
)
from tests.support.tasks.storage_comparison import Fixture, hashes
from tests.support.tasks.storage_comparison import fixture as fixture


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
