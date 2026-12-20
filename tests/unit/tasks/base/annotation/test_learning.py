from __future__ import annotations

from typing import Any

import pytest

from src.tasks.base.annotation.contracts import (
    content_digest,
)
from src.tasks.base.annotation.learning.adapters import NoAdditionalTeachers
from src.tasks.base.annotation.learning.validation import check_partitions
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.base.annotation.learning_fixtures import (
    Environment,
    stale_failure,
)
from tests.support.tasks.base.annotation.learning_fixtures import env as env


def test_model_bootstrap_protection_failure_cannot_publish_a_pointer(
    env: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.base.annotation.storage.catalog import StorageCatalog

    registry = env.learning.models
    candidate = env.model.model_copy(update={"task": "another"})
    original = registry.catalog.protect
    before = StorageCatalog(env.layout).snapshot().digest

    def crash(*args: Any, **kwargs: Any) -> None:
        original(*args, **kwargs)
        raise RuntimeError("after model protection")

    with monkeypatch.context() as patch:
        patch.setattr(registry.catalog, "protect", crash)
        with pytest.raises(RuntimeError, match="after model protection"):
            registry.bootstrap(candidate, env.common)
    assert StorageCatalog(env.layout).snapshot().digest == before
    with pytest.raises(ValueError, match="no explicitly adopted"):
        registry.current("another")
    assert registry.bootstrap(candidate, env.common).model == candidate


@pytest.mark.parametrize(
    ("options", "state"),
    [
        ({"incomplete": True}, "annotation_incomplete"),
        ({"added": False}, "no_additional_teachers"),
        ({"configured": False}, "not_configured"),
    ],
)
def test_missing_products_and_teachers_do_not_enqueue(
    env: Environment, options: dict, state: str
) -> None:
    completion = env.campaign(**options)
    for _ in range(2):
        result = env.learning.register(completion, env.adapter)
        assert result.status == state and result.intent is None
    assert env.executor.accepted == []
    assert env.learning.models.current("detector").model == env.model


@pytest.mark.parametrize("identity", ["val", "test"])
def test_source_and_clip_leakage_is_rejected_before_registration(
    env: Environment, identity: str
) -> None:
    with pytest.raises(ValueError, match="overlap"):
        env.learning.register(env.campaign(overlap=identity), env.adapter)
    assert env.executor.accepted == []


@pytest.mark.parametrize("split", ["validation", "test"])
@pytest.mark.parametrize("identity", ["sources", "clips"])
def test_source_and_clip_leakage_are_independently_rejected(
    env: Environment, split: str, identity: str,
) -> None:
    train = env.partition("train", "separate-train")
    holdout = env.val if split == "validation" else env.test
    overlapping = holdout.model_copy(update={identity: getattr(train, identity)})
    with pytest.raises(ValueError, match="overlap"):
        check_partitions(train, overlapping)


def test_unassigned_new_clips_are_not_misclassified_as_no_teachers(env: Environment) -> None:
    completion = env.campaign(added_clips=(content_digest("unassigned"),))
    with pytest.raises(ValueError, match="missing from the declared"):
        env.learning.register(completion, env.adapter)
    assert env.executor.accepted == []


def test_task_can_report_no_eligible_new_teachers(
    env: Environment, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        env.adapter, "validate_intent",
        lambda *_: NoAdditionalTeachers("all new labels masked by the pinned task recipe"),
    )
    completion = env.campaign()
    for _ in range(2):
        result = env.learning.register(completion, env.adapter)
        assert result.status == "no_additional_teachers" and result.intent is None
        assert "masked" in result.reason
    assert env.executor.accepted == []
    assert env.learning.models.current("detector").generation == 1


def test_retry_rejects_unconfirmed_old_job(
    env: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    intent, _launch, directory = stale_failure(env, "train")
    monkeypatch.setattr(env.executor, "status", lambda _ref: {"state": "interrupted"})
    with pytest.raises(ValueError, match="termination is unconfirmed"):
        env.learning.retry(intent, env.adapter, "train", reason="recover")
    assert not (directory.parent / "2").exists()
    assert len(env.executor.accepted) == 1
