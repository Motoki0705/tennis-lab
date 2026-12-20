from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
    write_asset,
)
from src.tasks.base.annotation.benchmarks.capture import observe
from src.tasks.base.annotation.benchmarks.contracts import (
    ComparisonReport,
    ComparisonSpec,
    Observation,
)
from src.tasks.base.annotation.benchmarks.report import (
    _Resources,
    build_report,
    summarize_usage,
)
from src.tasks.base.annotation.resources import ResourceManager
from src.tasks.base.annotation.telemetry.capture import capture
from src.tasks.base.annotation.telemetry.contracts import (
    ImageInput,
    ResponseEntry,
    ResponsePage,
    ResponseRecord,
    TelemetryReport,
    ToolOutput,
    Usage,
)
from src.tasks.base.annotation.workers.contracts import (
    Launch,
)
from tests.support.annotation_benchmarks import Fixture, sample
from tests.support.tasks.base.annotation.benchmarks_inputs import fixture as fixture
from tests.support.tasks.base.annotation.benchmarks_inputs import report


def test_observer_preserves_shared_baseline_and_stop(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = fixture.manager.scope.baseline
    monkeypatch.setattr(
        ResourceManager, "poll", lambda self: sample(stopped="disk reserve")
    )
    with fixture.manager.registry.transaction() as db:
        db.execute("UPDATE resource_scopes SET stop_reason='disk reserve'")
    for ref in fixture.specs:
        observe(fixture.layout, ref)
    result = report(fixture)
    assert all(row.execution == "budget_stopped" for row in result.conditions)
    reopened = ResourceManager(fixture.layout, fixture.manager.reference)
    assert reopened.scope.baseline == baseline
    assert reopened.scope.previously_allocated_bytes == 17
    assert reopened.scope.previously_used_gpu_seconds == 7
    with reopened.registry.transaction() as db:
        assert (
            db.execute("SELECT stop_reason FROM resource_scopes").fetchone()[0]
            == "disk reserve"
        )


def test_observer_records_running_attempt_and_retains_sequence(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture.attempt()
    monkeypatch.setattr(ResourceManager, "poll", lambda self: sample())
    one = read_document(
        fixture.layout, observe(fixture.layout, fixture.specs[0]), Observation
    )
    two = read_document(
        fixture.layout, observe(fixture.layout, fixture.specs[0]), Observation
    )
    assert (one.sequence, two.sequence) == (1, 2)
    assert one.task_states == {"running": 1}
    assert len(one.attempts) == 1 and one.live == ()
    assert report(fixture).conditions[0].resources.samples == 1


def test_unresolved_worker_and_quality_attachment_are_not_passes(
    fixture: Fixture,
) -> None:
    attempt = fixture.attempt(state="deferred")
    fixture.observation(attempts=(attempt,), task_states={"deferred": 1})
    spec = ComparisonSpec(
        benchmark_id="benchmark",
        conditions=fixture.specs,
        quality_policy=fixture.blob,
        quality_evidence=(fixture.blob,),
    )
    result = read_document(
        fixture.layout,
        build_report(fixture.layout, fixture.save(spec)),
        ComparisonReport,
    )
    assert result.conditions[0].execution == "blocked"
    assert (
        result.quality == "requires_task_evaluation"
        and result.acceptance == "unverified"
    )


@pytest.mark.parametrize("notifications", [0, 2])
@pytest.mark.parametrize("observed_position", ["none", "first", "last"])
def test_usage_preserves_attempts_without_response_records(
    fixture: Fixture, notifications: int, observed_position: str
) -> None:
    known = dict.fromkeys(Usage.model_fields, 0)
    known.update(input_tokens=100, output_tokens=10, total_tokens=110)
    measurements = [False, False]
    if observed_position == "first":
        measurements.insert(0, True)
    elif observed_position == "last":
        measurements.append(True)
    attempts = []
    for number, measured in enumerate(measurements, 1):
        attempt = fixture.exit(fixture.attempt(number=number))
        assert attempt.execution is not None
        launch = read_document(fixture.layout, attempt.launch, Launch)
        rows: list[dict[str, object]] = [
            {
                "type": "session_meta",
                "payload": {
                    "id": "fixture-thread",
                    "cwd": str(Path(launch.directory) / "work"),
                },
            },
            {"type": "turn_context", "payload": {"model": "gpt-6.1-sol"}},
        ]
        rows.extend(
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {"total_token_usage": known},
                },
            }
            for _ in range(notifications)
        )
        if measured:
            rows.append(
                {
                    "type": "token_usage_record",
                    "payload": {"response_id": "response-1", "usage": known},
                }
            )
        rollout = Path(launch.directory) / "rollout.jsonl"
        rollout.write_text("".join(json.dumps(row) + "\n" for row in rows))
        telemetry = capture(
            fixture.layout, attempt.launch, attempt.execution, (), rollout=rollout
        )
        attempts.append(attempt.model_copy(update={"telemetry": telemetry}))
    fixture.observation(attempts=tuple(attempts))
    summary = report(fixture).conditions[0].usage
    assert summary.attempts == summary.reports == len(measurements)
    assert summary.missing_reports == summary.missing_response_ids == 0
    assert summary.exact_api_responses is None
    assert summary.totals == dict.fromkeys(Usage.model_fields)
    assert summary.known_responses == (observed_position != "none")
    assert summary.known_subtotals == (
        known if observed_position != "none" else dict.fromkeys(Usage.model_fields, 0)
    )
    assert summary.unobserved_response_attempts == 2
    assert summary.missing_metric_counts == dict.fromkeys(Usage.model_fields, 0)


def test_usage_keeps_equal_response_ids_from_distinct_attempts(fixture: Fixture) -> None:
    attempts = []
    known = dict.fromkeys(Usage.model_fields, 0)
    known.update(input_tokens=100, output_tokens=10, total_tokens=110)
    for number in (1, 2):
        attempt = fixture.exit(fixture.attempt(number=number))
        assert attempt.execution is not None
        launch = read_document(fixture.layout, attempt.launch, Launch)
        response = {"type": "token_usage_record", "payload": {"response_id": "same-id", "usage": known}}
        rows = [
            {"type": "session_meta", "payload": {"id": "fixture-thread", "cwd": str(Path(launch.directory) / "work")}},
            {"type": "turn_context", "payload": {"model": "gpt-6.1-sol"}},
            response,
            response,
        ]
        rollout = Path(launch.directory) / "rollout.jsonl"
        rollout.write_text("".join(json.dumps(row) + "\n" for row in rows))
        telemetry = capture(fixture.layout, attempt.launch, attempt.execution, (), rollout=rollout)
        attempts.append(attempt.model_copy(update={"telemetry": telemetry}))
    fixture.observation(attempts=tuple(attempts))
    summary = report(fixture).conditions[0].usage
    assert summary.attempts == summary.reports == 2
    assert summary.known_responses == summary.exact_api_responses == 2
    assert summary.totals == {key: value * 2 for key, value in known.items()}


def test_usage_aggregates_unique_responses_images_and_missing_fields(
    fixture: Fixture,
) -> None:
    attempt = fixture.exit(fixture.attempt())
    assert attempt.execution is not None
    picture = write_asset(
        fixture.layout,
        fixture.layout.path("cache", "fixture.png"),
        b"immutable synthetic image bytes",
    )
    image = ImageInput(
        image=picture,
        width=2,
        height=2,
        detail=None,
        rollout_line=1,
        block_index=0,
        source=None,
        binding="unbound",
    )
    output = ToolOutput(
        call_id="tool-1",
        name="render",
        input_digest=fixture.blob.digest,
        input_chars=5,
        input_timestamp=None,
        output_digest=fixture.blob.digest,
        text_chars=7,
        output_line=1,
        timestamp=None,
        images=(image, image),
        observed_view_paths=(),
        category="exploration.v1",
    )
    response = fixture.save(
        ResponseRecord(
            index=1,
            response_id="response-1",
            thread_id="fixture-thread",
            session_id=None,
            turn_id=None,
            root_turn_id=None,
            rollout_line=1,
            timestamp=None,
            usage=Usage(input_tokens=100, output_tokens=10, total_tokens=110),
            logged_thread_usage=None,
            logged_turn_usage=None,
            context_window=None,
            context_proxy_tokens=110,
            tool_outputs=(output,),
        )
    )
    page = fixture.save(
        ResponsePage(
            entries=(
                ResponseEntry(
                    index=1,
                    response_id="response-1",
                    record=response,
                    page=fixture.blob,
                    images=2,
                    text_chars=7,
                    input_tokens=100,
                    output_tokens=10,
                ),
            )
        )
    )
    orphan = write_asset(
        fixture.layout,
        fixture.layout.path("campaigns", "inputs", "orphans.json"),
        b"[]",
    )
    telemetry = fixture.save(
        TelemetryReport(
            launch=attempt.launch,
            execution=attempt.execution,
            thread_id="fixture-thread",
            rollout_path="synthetic.jsonl",
            rollout_digest=fixture.blob.digest,
            rollout_bytes=0,
            cli_version="fixture",
            model_provider="fixture",
            model_contexts=("gpt-6.1-sol",),
            responses=1,
            duplicate_usage_records=9,
            conflicting_usage_records=0,
            missing_response_ids=0,
            missing_usage=0,
            token_notifications=20,
            compactions=1,
            orphan_outputs=orphan,
            orphan_output_count=0,
            pages=(page,),
            index_page=fixture.blob,
            totals={},
            known_subtotals={},
            missing_metric_counts={},
            image_inputs=2,
            unbound_image_inputs=2,
            catalog_digest=fixture.blob.digest,
            classifier_id="fixture.v1",
            prompt_chars=13,
            elapsed_seconds=2.0,
        )
    )
    measured = attempt.model_copy(update={"telemetry": telemetry})
    summary = summarize_usage(fixture.layout, (measured,))
    assert summary.unobserved_response_attempts == 0
    assert (
        summary.exact_api_responses == 1
    )  # neither notifications nor duplicate usage records
    assert summary.totals["input_tokens"] == 100
    assert summary.totals["cached_input_tokens"] is None
    assert summary.image_bytes_with_repetition == picture.size_bytes * 2
    assert summary.unique_image_bytes == picture.size_bytes
    assert summary.tool_categories == {"exploration.v1": 1}
    assert (
        summary.tool_input_chars,
        summary.tool_output_chars,
        summary.compactions,
    ) == (5, 7, 1)
    missing = summarize_usage(fixture.layout, (measured, fixture.attempt(number=2)))
    assert (
        missing.exact_api_responses is None and missing.totals["input_tokens"] is None
    )
    assert missing.known_subtotals["input_tokens"] == 100


def test_monotonic_resource_timing_survives_wall_clock_regression(
    fixture: Fixture,
) -> None:
    first = sample(1).model_copy(
        update={
            "clock_boot_id": "boot",
            "measured_monotonic_ns": 5_000_000_000,
            "storage_measured_monotonic_ns": 3_000_000_000,
        }
    )
    second = sample(2).model_copy(
        update={
            "measured_at": "2026-10-14T23:59:58+00:00",
            "clock_boot_id": "boot",
            "measured_monotonic_ns": 8_000_000_000,
            "storage_measured_monotonic_ns": 3_000_000_000,
        }
    )
    fixture.observation(resources=first)
    fixture.observation(number=2, resources=second)
    result = report(fixture).conditions[0].resources
    assert result.maximum_sample_gap_seconds == 3
    assert result.maximum_storage_age_seconds == 5
    assert result.wall_clock_regressions == 1
    assert result.timing_bases == ("monotonic",)
    assert result.unmeasured_time_gaps == result.unknown_storage_age_samples == 0


def test_monotonic_resource_clock_must_match_boot_and_cannot_regress(
    fixture: Fixture,
) -> None:
    observation = read_document(fixture.layout, fixture.observation(), Observation)
    base = sample(1).model_copy(
        update={
            "clock_boot_id": "boot",
            "measured_monotonic_ns": 5_000_000_000,
            "storage_measured_monotonic_ns": 3_000_000_000,
        }
    )
    aggregate = _Resources()
    aggregate.add(observation.model_copy(update={"resources": base}))
    with pytest.raises(ValueError, match="another boot"):
        aggregate.add(
            observation.model_copy(
                update={"resources": base.model_copy(update={"clock_boot_id": "other"})}
            )
        )
    with pytest.raises(ValueError, match="moved backwards"):
        aggregate.add(
            observation.model_copy(
                update={
                    "resources": base.model_copy(
                        update={"measured_monotonic_ns": 4_000_000_000}
                    )
                }
            )
        )


def test_mixed_legacy_clock_and_missing_storage_age_are_explicit(
    fixture: Fixture,
) -> None:
    one = read_document(fixture.layout, fixture.observation(), Observation)
    aggregate = _Resources()
    aggregate.add(one)
    aggregate.add(
        one.model_copy(
            update={
                "resources": sample(2).model_copy(
                    update={
                        "clock_boot_id": "boot",
                        "measured_monotonic_ns": 8_000_000_000,
                    }
                )
            }
        )
    )
    result = aggregate.result()
    assert result.timing_bases == ("monotonic", "wall_clock")
    assert result.unknown_storage_age_samples == result.unmeasured_time_gaps == 1
    assert result.maximum_sample_gap_seconds is None
