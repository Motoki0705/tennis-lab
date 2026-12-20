from __future__ import annotations

import pytest

from src.tasks.base.annotation.storage import (
    StorageCatalog,
)
from tests.support.tasks.annotation_workers import (
    Setup,
    protected,
)
from tests.support.tasks.annotation_workers import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.annotation_workers import resource_pool as resource_pool
from tests.support.tasks.annotation_workers import setup as setup


def test_input_protection_failure_rolls_back_worker_registration(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = setup.pool()
    original = StorageCatalog.protect

    def fail(self: StorageCatalog, record: object, **kwargs: object) -> None:
        original(self, record, **kwargs)  # type: ignore[arg-type]
        raise RuntimeError("storage commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(StorageCatalog, "protect", fail)
        with pytest.raises(RuntimeError, match="storage commit failure"):
            pool.register(setup.request)
    with pytest.raises(KeyError):
        pool.ledger.task(setup.request.work_id)
    assert protected(pool) == set()
    pool.register(setup.request)
    assert setup.request.payload in protected(pool)


@pytest.mark.parametrize(
    ("stopped", "failure", "quota", "expected"),
    [
        ("timed_out", None, False, "timed_out"),
        ("timed_out", "usage limit", True, "quota"),
        ("timed_out", "external service unavailable", False, "failed"),
        ("cancelled", "usage limit", True, "cancelled"),
    ],
)
def test_timeout_does_not_hide_preceding_service_errors(
    stopped: str,
    failure: str | None,
    quota: bool,
    expected: str,
) -> None:
    from src.tasks.base.annotation.workers.supervisor import exit_status

    state, reason = exit_status(
        stopped, "supervisor stop", 124, ("thread", False, failure, quota)
    )
    assert state == expected
    assert reason == (failure if expected in {"failed", "quota"} else "supervisor stop")
