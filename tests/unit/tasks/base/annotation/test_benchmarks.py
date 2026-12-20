from __future__ import annotations

from dataclasses import replace

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.benchmarks.capture import live_workers, observe
from src.tasks.base.annotation.benchmarks.contracts import (
    ComparisonSpec,
    LiveWorker,
    Observation,
)
from src.tasks.base.annotation.benchmarks.report import (
    _Resources,
)
from src.tasks.base.annotation.benchmarks.validation import comparison, condition
from src.tasks.base.annotation.editing.contracts import ReviewContext
from src.tasks.base.annotation.predictions import PredictionReceipt
from src.tasks.base.annotation.resources import ResourceManager
from src.tasks.base.annotation.workers.contracts import (
    ChildIdentity,
    WorkRequest,
)
from src.tasks.base.annotation.workers.processes import ProcessIdentity
from tests.support.annotation_benchmarks import Fixture, sample
from tests.support.tasks.base.annotation.benchmarks_inputs import fixture as fixture
from tests.support.tasks.base.annotation.benchmarks_inputs import report


def identity(pid: int = 123) -> ChildIdentity:
    return ChildIdentity(
        pid=pid, start_ticks=10, group=100, session=100, boot_id="boot"
    )


def test_configured_fifty_reserved_slots_are_not_observed_concurrency(
    fixture: Fixture,
) -> None:
    fixture.observation(condition=2)
    result = report(fixture)
    assert [row.concurrency for row in result.conditions] == [
        "not_observed",
        "not_observed",
        "unreached",
    ]
    assert result.conditions[2].observed_real_workers_max == 0
    assert result.conditions[2].resources.owned_vram_observed_max_bytes is None
    assert result.quality == "policy_pending"
    assert result.acceptance == "unverified"


@pytest.mark.parametrize("change", ["effort", "code", "threads", "input", "scope"])
def test_comparison_rejects_changed_controls(fixture: Fixture, change: str) -> None:
    spec = fixture.conditions[1]
    plan = fixture.plans[1]
    if change == "effort":
        plan = plan.model_copy(update={"agent_effort": "low"})
    elif change == "code":
        plan = plan.model_copy(update={"code_commit": "f" * 40})
    elif change == "threads":
        stage = plan.resources.stages[0].model_copy(update={"threads_per_process": 2})
        plan = plan.model_copy(
            update={"resources": plan.resources.model_copy(update={"stages": (stage,)})}
        )
    elif change == "input":
        spec = spec.model_copy(update={"predictions": (fixture.blob,)})
    else:
        spec = spec.model_copy(
            update={
                "scope": fixture.save(
                    fixture.manager.scope.model_copy(
                        update={"scope_id": "reset-budget"}
                    )
                )
            }
        )
    spec = spec.model_copy(update={"plan": fixture.save(plan)})
    request = fixture.save(
        ComparisonSpec(
            benchmark_id="benchmark",
            conditions=(fixture.specs[0], fixture.save(spec), fixture.specs[2]),
            quality_policy=None,
        )
    )
    with pytest.raises(ValueError):
        comparison(fixture.layout, request)


def test_condition_rejects_mismatched_capacity_and_corrupt_prediction(
    fixture: Fixture,
) -> None:
    changed = fixture.save(
        fixture.conditions[0].model_copy(update={"target_workers": 25})
    )
    with pytest.raises(ValueError, match="capacity"):
        condition(fixture.layout, changed)
    fixture.layout.artifact_path(fixture.prediction).write_bytes(b"changed")
    with pytest.raises(ValueError, match="size changed"):
        condition(fixture.layout, fixture.specs[0])


@pytest.mark.parametrize("state", ["gone", "zombie", "reused", "live"])
def test_only_children_alive_on_both_sides_of_cut_count(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    child = identity()
    attempt = fixture.attempt(process=child)
    process = ProcessIdentity(**child.model_dump())
    second = (
        None
        if state == "gone"
        else (replace(process, start_ticks=11), "S")
        if state == "reused"
        else (process, "Z" if state == "zombie" else "S")
    )
    answers = iter(((process, "S"), second))
    monkeypatch.setattr(
        "src.tasks.base.annotation.benchmarks.capture.process_snapshot",
        lambda _pid: next(answers),
    )
    live, cut, before, after = live_workers(fixture.layout, (attempt,))
    assert len(live) == (state == "live")
    assert cut > 0 and before <= after
    if live:
        assert live[0].synthetic


def test_duplicate_child_identity_is_rejected(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = identity()
    first, second = (
        fixture.attempt(process=child),
        fixture.attempt(number=2, process=child),
    )
    monkeypatch.setattr(
        "src.tasks.base.annotation.benchmarks.capture.process_snapshot",
        lambda _pid: (ProcessIdentity(**child.model_dump()), "S"),
    )
    with pytest.raises(ValueError, match="same CLI child"):
        live_workers(fixture.layout, (first, second))


def test_synthetic_live_worker_never_satisfies_actual_acceptance(
    fixture: Fixture,
) -> None:
    attempt = fixture.attempt(process=identity())
    assert attempt.child is not None
    fixture.observation(
        attempts=(attempt,),
        live=(
            LiveWorker(
                launch=attempt.launch,
                child=attempt.child,
                stage="review",
                synthetic=True,
            ),
        ),
    )
    row = report(fixture).conditions[0]
    assert (
        row.observed_real_workers_max,
        row.observed_synthetic_workers_max,
        row.concurrency,
    ) == (0, 1, "synthetic_only")
    assert row.usage.missing_reports == 1
    assert row.usage.exact_api_responses is None
    assert row.usage.totals["input_tokens"] is None


def test_synthetic_evidence_cannot_be_relabeled_as_real(fixture: Fixture) -> None:
    attempt = fixture.attempt(process=identity())
    assert attempt.child is not None
    fixture.observation(
        attempts=(attempt,),
        live=(
            LiveWorker(
                launch=attempt.launch,
                child=attempt.child,
                stage="review",
                synthetic=False,
            ),
        ),
    )
    with pytest.raises(ValueError, match="provenance"):
        report(fixture)


@pytest.mark.parametrize("boundary", ["observe", "report"])
@pytest.mark.parametrize(
    "change",
    ["receipt", "manifest", "missing_manifest", "payload_receipt", "payload_manifest"],
)
def test_frozen_worker_inputs_reject_same_clip_with_different_references(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, boundary: str, change: str
) -> None:
    receipt = read_document(fixture.layout, fixture.prediction, PredictionReceipt)
    other_manifest = fixture.save(fixture.manifest.model_copy(update={"width": 3}))
    changed_manifest = read_document(
        fixture.layout, other_manifest, type(fixture.manifest)
    )
    assert changed_manifest.clip_id == fixture.manifest.clip_id
    other_prediction = fixture.save(
        receipt.model_copy(
            update={
                "prediction": receipt.prediction.model_copy(
                    update={"artifact": other_manifest}
                )
            }
        )
    )
    prediction = other_prediction if change == "receipt" else fixture.prediction
    manifest = other_manifest if change == "manifest" else receipt.context.manifest
    request = WorkRequest(
        adapter="fixture",
        adapter_version="v1",
        stage="review",
        subject_id=fixture.manifest.clip_id,
        payload=fixture.save(
            ReviewContext(
                plan=fixture.conditions[0].plan,
                task="fixture",
                manifest=other_manifest if change == "payload_manifest" else manifest,
                prediction=other_prediction
                if change == "payload_receipt"
                else prediction,
            )
        ),
        inputs=(prediction,)
        if change == "missing_manifest"
        else (manifest, prediction),
    )
    attempt = fixture.attempt(request=request)
    monkeypatch.setattr(ResourceManager, "poll", lambda self: sample())
    if boundary == "report":
        fixture.observation(attempts=(attempt,))
    with pytest.raises(ValueError, match="frozen"):
        if boundary == "observe":
            observe(fixture.layout, fixture.specs[0])
        else:
            report(fixture)


def test_observation_limit_and_spec_change_are_not_silent_resets(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ResourceManager, "poll", lambda self: sample())
    small = fixture.save(
        fixture.conditions[0].model_copy(update={"maximum_observations": 1})
    )
    observe(fixture.layout, small)
    with pytest.raises(ValueError, match="limit"):
        observe(fixture.layout, small)
    with pytest.raises(ValueError, match="specification changed"):
        observe(fixture.layout, fixture.specs[0])


def test_resource_summary_separates_process_identity_and_stale_samples(
    fixture: Fixture,
) -> None:
    one = read_document(fixture.layout, fixture.observation(), Observation)
    aggregate = _Resources()
    aggregate.add(one)
    aggregate.add(one)  # poll cache is not an additional resource measurement
    aggregate.add(one.model_copy(update={"resources": sample(3)}))
    aggregate.add(one.model_copy(update={"resources": sample(4, ticks=200)}))
    result = aggregate.result()
    assert result.samples == 3
    assert (
        result.pss_observed_max_bytes == 40 and result.maximum_sample_gap_seconds == 2
    )
    assert result.maximum_storage_age_seconds == 4
    assert (result.read_bytes_observed_deltas, result.write_bytes_observed_deltas) == (
        200,
        400,
    )
    assert result.gpu_charged_seconds_delta == 3
    assert (
        result.unavailable_gpu_samples == 3
        and result.device_vram_observed_max_bytes is None
    )


def test_resource_counter_reset_and_foreign_scope_are_rejected(
    fixture: Fixture,
) -> None:
    one = read_document(fixture.layout, fixture.observation(), Observation)
    aggregate = _Resources()
    aggregate.add(one)
    with pytest.raises(ValueError, match="GPU usage decreased"):
        aggregate.add(
            one.model_copy(
                update={
                    "resources": sample(2).model_copy(
                        update={"gpu_charged_seconds": 0.0}
                    )
                }
            )
        )
    fixture.observation(
        number=2, resources=sample(2).model_copy(update={"scope_id": "another"})
    )
    with pytest.raises(ValueError, match="sequence/specification"):
        report(fixture)
