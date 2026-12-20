from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
    write_asset,
)
from src.tasks.base.annotation.telemetry.capture import (
    capture,
    iter_responses,
    locate_rollout,
    presented_images,
    verify_report,
)
from src.tasks.base.annotation.telemetry.contracts import (
    RenderedImage,
    ResponsePage,
)
from src.tasks.base.annotation.workers.contracts import (
    ExitReceipt,
    Launch,
)
from tests.support.tasks.base.annotation.telemetry_fixtures import (
    Fixture,
    event,
    picture,
    usage,
)
from tests.support.tasks.base.annotation.telemetry_fixtures import fixture as fixture


def test_distinct_responses_receive_preceding_outputs_and_usage_is_not_notifications(
    fixture: Fixture,
) -> None:
    ref = fixture.run(
        event("event_msg", type="token_count", info={"model_context_window": 400000}),
        usage("response-1"),
        *fixture.tool("view", images=(picture(),)),
        usage("response-1"),
        event("event_msg", type="token_count", info={"model_context_window": 400000}),
        usage("response-2"),
        usage("response-2"),
        classifier=lambda name, raw: "render" if name == "exec" else "unknown",
        classifier_id="fixture.v1",
    )
    report = verify_report(fixture.layout, ref)
    first, second = tuple(iter_responses(fixture.layout, ref))
    assert not first.tool_outputs
    output = second.tool_outputs[0]
    assert output.category == "render" and output.text_chars == 3
    assert output.images[0].source == fixture.catalog[0]
    assert output.images[0].image == fixture.catalog[0].image
    assert not fixture.layout.path("cache", "presented-images").exists()
    assert second.context_window == 400000 and second.context_proxy_tokens == 110
    assert report.responses == 2 and report.duplicate_usage_records == 2
    assert report.token_notifications == 2 and report.totals["input_tokens"] == 200
    assert (
        report.totals["output_tokens"] == 20
        and report.totals["reasoning_output_tokens"] == 12
    )
    assert presented_images(fixture.layout, ref) == (fixture.catalog[0].image,)
    assert report.prompt_chars == 7 and report.elapsed_seconds == 60
    assert (
        capture(
            fixture.layout,
            fixture.launch,
            fixture.execution,
            fixture.catalog,
            rollout=fixture.rollout,
            classifier=lambda *_: "render",
            classifier_id="fixture.v1",
        )
        == ref
    )
    with pytest.raises(ValueError, match="input changed"):
        capture(
            fixture.layout,
            fixture.launch,
            fixture.execution,
            fixture.catalog,
            rollout=fixture.rollout,
        )


def test_missing_ids_or_usage_are_unknown_and_images_do_not_jump_to_later_response(
    fixture: Fixture,
) -> None:
    ref = fixture.run(
        *fixture.tool("view", images=(picture(),)),
        usage(None),
        event("token_usage_record", response_id="has-id", usage=None),
        usage("partial", output_tokens=None),
    )
    report = verify_report(fixture.layout, ref)
    assert (
        report.responses == 2
        and report.missing_response_ids == 1
        and report.missing_usage == 1
    )
    assert (
        report.orphan_output_count == 1
        and report.known_subtotals["input_tokens"] == 100
    )
    assert all(value is None for value in report.totals.values())
    assert not presented_images(fixture.layout, ref)
    assert all(
        not response.tool_outputs for response in iter_responses(fixture.layout, ref)
    )


@pytest.mark.parametrize("notifications", [0, 2])
def test_unobserved_response_usage_has_unknown_totals(
    fixture: Fixture, notifications: int
) -> None:
    ref = fixture.run(
        *[
            event(
                "event_msg",
                type="token_count",
                info={
                    "model_context_window": 400000,
                    "total_token_usage": {"input_tokens": 100, "output_tokens": 10},
                },
            )
            for _ in range(notifications)
        ]
    )
    report = verify_report(fixture.layout, ref)
    assert report.responses == 0 and report.token_notifications == notifications
    assert all(value is None for value in report.totals.values())
    assert all(value == 0 for value in report.known_subtotals.values())
    assert not tuple(iter_responses(fixture.layout, ref))
    assert "応答別usage未観測" in fixture.layout.artifact_path(
        report.index_page
    ).read_text()


def test_observed_zero_usage_remains_zero(fixture: Fixture) -> None:
    ref = fixture.run(
        usage(
            "zero",
            input_tokens=0,
            cached_input_tokens=0,
            cache_write_input_tokens=0,
            output_tokens=0,
            reasoning_output_tokens=0,
            total_tokens=0,
        )
    )
    report = verify_report(fixture.layout, ref)
    assert report.responses == 1
    assert all(value == 0 for value in report.totals.values())


def test_conflicting_duplicate_is_visible_and_cannot_prove_presentation(
    fixture: Fixture,
) -> None:
    ref = fixture.run(
        *fixture.tool("view", images=(picture(),)),
        usage("a"),
        usage("a", input_tokens=101),
    )
    report = verify_report(fixture.layout, ref)
    assert (
        report.conflicting_usage_records == 1
        and report.known_subtotals["input_tokens"] == 100
    )
    assert report.totals["input_tokens"] is None
    with pytest.raises(ValueError, match="conflicting"):
        presented_images(fixture.layout, ref)


def test_unique_view_path_reuses_only_the_matching_immutable_image(
    fixture: Fixture,
) -> None:
    original = fixture.catalog[0]
    second = RenderedImage(
        image=write_asset(
            fixture.layout, fixture.layout.path("cache", "same.png"), picture()
        ),
        metadata=write_asset(
            fixture.layout, fixture.layout.path("cache", "other.json"), b'{"frame":11}'
        ),
    )
    fixture.catalog = (original, second)
    tool = fixture.tool("view", images=(picture(),))
    ref = fixture.run(
        tool[0],
        event(
            "event_msg",
            type="item_completed",
            item={
                "type": "ImageView",
                "path": fixture.layout.artifact_path(second.image).as_uri(),
            },
        ),
        tool[1],
        usage("a"),
    )
    image = next(iter_responses(fixture.layout, ref)).tool_outputs[0].images[0]
    assert image.binding == "exact_bytes_and_view_path"
    assert image.image == second.image and image.source == second
    assert not fixture.layout.path("cache", "presented-images").exists()
    verify_report(fixture.layout, ref)


def test_shared_renderer_image_corruption_is_detected(fixture: Fixture) -> None:
    ref = fixture.run(*fixture.tool("view", images=(picture(),)), usage("a"))
    fixture.layout.artifact_path(fixture.catalog[0].image).write_bytes(picture("blue"))
    with pytest.raises(ValueError, match="artifact (hash|missing or size) changed"):
        verify_report(fixture.layout, ref)


@pytest.mark.parametrize(
    "field,value", [("id", "other-thread"), ("cwd", "/other/attempt")]
)
def test_rollout_identity_is_exact(fixture: Fixture, field: str, value: str) -> None:
    fixture.prefix[0]["payload"][field] = value
    with pytest.raises(ValueError, match="identity/CWD"):
        fixture.run(usage("a"))


def test_model_mismatch_cannot_support_adoption(fixture: Fixture) -> None:
    fixture.prefix[1]["payload"]["model"] = "different-model"
    ref = fixture.run(usage("a"))
    with pytest.raises(ValueError, match="model"):
        presented_images(fixture.layout, ref)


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


def test_rollout_locator_never_chooses_latest_or_another_thread(
    fixture: Fixture,
) -> None:
    launch = read_document(fixture.layout, fixture.launch, Launch)
    execution = read_document(fixture.layout, fixture.execution, ExitReceipt)
    root = Path(launch.codex_home) / "sessions" / "2026" / "10" / "14"
    root.mkdir(parents=True)
    (root / "rollout-newer-unrelated.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="found 0"):
        locate_rollout(launch, execution)
    target = root / f"rollout-2026-{execution.thread_id}.jsonl"
    target.write_text("{}")
    assert locate_rollout(launch, execution) == target
    (root / f"rollout-duplicate-{execution.thread_id}.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="found 2"):
        locate_rollout(launch, execution)


def test_usage_preserves_turn_totals_cache_write_and_thread_identity(
    fixture: Fixture,
) -> None:
    execution = read_document(fixture.layout, fixture.execution, ExitReceipt)
    record = usage("a", cache_write_input_tokens=12)
    record["payload"].update(
        thread_id=execution.thread_id,
        session_id=execution.thread_id,
        turn_id="turn-2",
        root_turn_id="turn-1",
        turn_token_usage={"input_tokens": 500},
        thread_token_usage={"input_tokens": 800},
    )
    ref = fixture.run(record)
    response = next(iter_responses(fixture.layout, ref))
    assert response.logged_thread_usage is not None
    assert response.logged_turn_usage is not None
    assert response.usage is not None
    assert response.logged_thread_usage.input_tokens == 800
    assert response.logged_turn_usage.input_tokens == 500
    assert (
        response.usage.input_tokens == 100
        and response.usage.cache_write_input_tokens == 12
    )
    assert response.turn_id == "turn-2" and response.root_turn_id == "turn-1"
    assert verify_report(fixture.layout, ref).totals["cache_write_input_tokens"] == 12


def test_foreign_usage_record_is_rejected_even_with_correct_session_header(
    fixture: Fixture,
) -> None:
    record = usage("a")
    record["payload"]["thread_id"] = "other-thread"
    with pytest.raises(ValueError, match="another thread/session"):
        fixture.run(record)
