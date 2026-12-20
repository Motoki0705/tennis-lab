from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from src.tasks.annotation.contracts import (
    AcquireOperation,
    OperationInput,
    OperationReceipt,
    PredictOperation,
    PrepareOperation,
    RestoreSourceOperation,
    ScreenOperation,
)
from src.tasks.annotation.controller import Controller
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.collection.contracts import (
    PreparationReceipt,
    SelectionReceipt,
)
from src.tasks.base.annotation.collection.service import SourceExcluded
from src.tasks.base.annotation.contracts import ArtifactRef, ClipManifest
from src.tasks.base.annotation.media import probe_video
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.predictions import (
    PredictionContext,
    PredictionReceipt,
)
from src.tasks.base.annotation.screening.contracts import (
    ClipDecision,
    Interval,
    PresentedImages,
    PreviewReceipt,
    ScreeningPolicy,
    ScreeningRequest,
    SourceDecision,
)
from src.tasks.base.annotation.screening.service import (
    attempt_directory,
    request_preview,
)
from src.tasks.base.annotation.storage import StorageCatalog
from tests.support.tasks.annotation import record_stage
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.base.annotation.screening_fixtures import (
    excluded_worker,
    finish_preview,
    run_source_operation,
)
from tests.support.tasks.screening import (
    Example,
    controller_for,
    create_controller,
    make_example,
    setup,
)
from tests.support.tasks.screening import example as example


def test_rounded_source_end_finalizes_and_prepares_last_frame(tmp_path: Path) -> None:
    layout, screening, source = setup(tmp_path, fps=30, frame_count=500)
    ref = screening.request(
        screening.prepare(source.source_id),
        layout.path(
            "campaigns",
            screening.plan.campaign_id,
            "workers",
            source.source_id,
            "attempt-1",
        ),
    )
    request = read_document(layout, ref, ScreeningRequest)
    timeline = probe_video(layout.artifact_path(request.source.media))
    assert len(timeline.pts) == 500
    assert timeline.boundary(500) == Fraction(50, 3)
    assert Fraction(str(request.source_duration)) > timeline.boundary(500)
    stop = request.source_duration
    start = stop - 15.0
    detail_ref = request_preview(layout, request, start=start, stop=stop, step=0.5)
    detail = read_document(layout, detail_ref, PreviewReceipt)
    example = Example(layout, screening, source, ref, request, detail_ref, detail)
    decision = example.decision()
    clip = decision.clips[0].model_copy(update={"start": start, "stop": stop})
    selection_ref = example.finish(
        decision=decision.model_copy(update={"clips": (clip,)})
    )
    selection = read_document(layout, selection_ref, SelectionReceipt)
    assert selection.windows[0].stop == stop
    prepared_ref = screening.collection.prepare(source.source_id)
    prepared = read_document(layout, prepared_ref, PreparationReceipt)
    manifest = read_document(layout, prepared.clips[0], ClipManifest)
    assert manifest.source_range.stop == 500
    assert manifest.frames[-1].source_frame_index == 499
    assert manifest.frames[-1].source_pts == timeline.pts[-1]
    assert manifest.frames[-1].duration_pts == timeline.durations[-1]
    assert screening.collection.prepare(source.source_id) == prepared_ref


@pytest.mark.parametrize("fps", [25, Fraction(30000, 1001)], ids=["25fps", "29.97fps"])
@pytest.mark.parametrize("start", [0.0, 0.01])
def test_standard_detail_sampling_finalizes_at_fractional_frame_steps(
    tmp_path: Path,
    fps: int | Fraction,
    start: float,
) -> None:
    layout, screening, source = setup(tmp_path, fps=fps)
    ref = screening.request(
        screening.prepare(source.source_id),
        layout.path(
            "campaigns",
            screening.plan.campaign_id,
            "workers",
            source.source_id,
            "attempt-1",
        ),
    )
    request = read_document(layout, ref, ScreeningRequest)
    detail_ref = request_preview(
        layout, request, start=start, stop=start + 15.0, step=0.5
    )
    detail = read_document(layout, detail_ref, PreviewReceipt)
    example = Example(layout, screening, source, ref, request, detail_ref, detail)
    decision = example.decision()
    clip = decision.clips[0].model_copy(update={"start": start, "stop": start + 15.0})
    selection = read_document(
        layout,
        example.finish(decision=decision.model_copy(update={"clips": (clip,)})),
        SelectionReceipt,
    )
    assert len(selection.windows) == 1
    assert (selection.windows[0].start, selection.windows[0].stop) == (
        start,
        start + 15.0,
    )
    times = [Fraction(str(start))]
    times.extend(
        (sample.source_pts - request.source_origin_pts) * Fraction(request.time_base)
        for page in detail.pages
        for sample in page.samples
    )
    times.append(Fraction(str(start + 15.0)))
    assert all(
        0 <= b - a <= Fraction(1, 2) for a, b in zip(times, times[1:], strict=False)
    )
    assert len(times[1:-1]) == len(set(times[1:-1]))
    assert all(len(page.samples) <= 24 for page in detail.pages)


@pytest.mark.parametrize(
    ("fps", "timestamps_ms", "start"),
    [
        pytest.param(1, None, 0.0, id="low-fps"),
        pytest.param(
            10,
            tuple(t for t in range(0, 32000, 100) if not 11600 <= t < 12600),
            0.0,
            id="vfr-gap-between-pages",
        ),
        pytest.param(
            10,
            (0, *range(1000, 32000, 100)),
            0.1,
            id="vfr-window-start-gap",
        ),
        pytest.param(
            10,
            tuple(t for t in range(0, 32000, 100) if not 14100 <= t < 15000),
            0.0,
            id="vfr-window-end-gap",
        ),
    ],
)
def test_detail_requires_actual_pts_density_at_boundaries_and_between_samples(
    tmp_path: Path, fps: int, timestamps_ms: tuple[int, ...] | None, start: float
) -> None:
    layout, screening, source = setup(tmp_path, fps=fps, timestamps_ms=timestamps_ms)
    ref = screening.request(
        screening.prepare(source.source_id),
        layout.path(
            "campaigns",
            screening.plan.campaign_id,
            "workers",
            source.source_id,
            "attempt-1",
        ),
    )
    request = read_document(layout, ref, ScreeningRequest)
    detail_ref = request_preview(
        layout, request, start=start, stop=start + 15.0, step=0.5
    )
    detail = read_document(layout, detail_ref, PreviewReceipt)
    example = Example(layout, screening, source, ref, request, detail_ref, detail)
    decision = example.decision()
    clip = decision.clips[0].model_copy(update={"start": start, "stop": start + 15.0})
    with pytest.raises(ValueError, match="actual PTS"):
        example.finish(decision=decision.model_copy(update={"clips": (clip,)}))
    assert (
        screening.collection.ledger.source(screening.plan, source.source_id)["state"]
        == "acquired"
    )
    assert not (attempt_directory(layout, request) / "selection.json").exists()


@pytest.mark.parametrize("outside_gap", [False, True])
def test_vfr_detail_with_sufficient_actual_pts_density_can_be_selected(
    tmp_path: Path, outside_gap: bool
) -> None:
    # Variable frame durations, with an optional sparse interval outside the clip.
    timestamps = tuple(
        base + offset
        for base in range(0, 32000, 500)
        for offset in (0, 100, 300)
        if not (outside_gap and 25000 < base + offset < 26000)
    )
    layout, screening, source = setup(tmp_path, timestamps_ms=timestamps)
    ref = screening.request(
        screening.prepare(source.source_id),
        layout.path(
            "campaigns",
            screening.plan.campaign_id,
            "workers",
            source.source_id,
            "attempt-1",
        ),
    )
    request = read_document(layout, ref, ScreeningRequest)
    detail_ref = request_preview(layout, request, start=0.0, stop=32.0, step=0.5)
    detail = read_document(layout, detail_ref, PreviewReceipt)
    example = Example(layout, screening, source, ref, request, detail_ref, detail)
    selection = read_document(layout, example.finish(), SelectionReceipt)
    assert len(selection.windows) == 1
    assert (selection.windows[0].start, selection.windows[0].stop) == (0.0, 15.0)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"in_play": (Interval(start=0.0, stop=7.5),)}, "strictly more"),
        pytest.param(
            {"in_play": (Interval(start=0.8, stop=8.3),)},
            "strictly more",
            id="nonzero-start-half-play",
        ),
        pytest.param(
            {"in_play": (Interval(start=0.8, stop=4.3), Interval(start=4.8, stop=8.8))},
            "strictly more",
            id="multiple-intervals-half-play",
        ),
        ({"normal_speed": False}, "slow-motion"),
        ({"stop": 16.0}, "15 seconds"),
        (
            {
                "start": 20.0,
                "stop": 35.0,
                "in_play": (Interval(start=22.0, stop=32.0),),
            },
            "beyond",
        ),
    ],
)
def test_invalid_window_is_not_selected(
    example: Example, change: dict[str, object], message: str
) -> None:
    decision = example.decision()
    clip = ClipDecision.model_validate_json(
        json.dumps(decision.clips[0].model_copy(update=change).model_dump(mode="json"))
    )
    with pytest.raises(ValueError, match=message):
        example.finish(decision=decision.model_copy(update={"clips": (clip,)}))
    assert (
        example.screening.collection.ledger.source(
            example.screening.plan, example.source.source_id
        )["state"]
        == "acquired"
    )


@pytest.mark.parametrize(
    "in_play",
    [
        (Interval(start=0.8, stop=8.300000001),),
        (Interval(start=0.8, stop=4.3), Interval(start=4.8, stop=8.800000001)),
    ],
)
def test_play_just_over_half_is_accepted_without_rounding(
    in_play: tuple[Interval, ...],
) -> None:
    clip = ClipDecision(
        start=0.0,
        stop=15.0,
        normal_speed=True,
        in_play=in_play,
        reason="synthetic strict boundary test",
        evidence_images=("fixture.jpg",),
    )
    clip.validate_policy(ScreeningPolicy())


def test_generated_or_partly_shown_images_cannot_be_adopted(example: Example) -> None:
    overview = read_document(example.layout, example.request.overview, PreviewReceipt)
    with pytest.raises(ValueError, match="overview pages"):
        example.finish(shown=(), name="none")
    with pytest.raises(ValueError, match="unpresented"):
        example.finish(
            shown=tuple(page.image for page in overview.pages), name="overview-only"
        )
    decision = example.decision()
    clip = decision.clips[0].model_copy(
        update={"evidence_images": (example.detail.pages[0].image.path,)}
    )
    with pytest.raises(ValueError, match="whole window"):
        example.finish(
            decision=decision.model_copy(update={"clips": (clip,)}),
            shown=(
                *tuple(page.image for page in overview.pages),
                example.detail.pages[0].image,
            ),
            name="half-detail",
        )


def test_empty_selection_preserves_reason_and_releases_lead(example: Example) -> None:
    receipt = example.finish(decision=example.decision(empty=True))
    selection = read_document(example.layout, receipt, SelectionReceipt)
    assert selection.windows == () and selection.shortage_reason == "no play"
    assert (
        example.screening.collection.ledger.source(
            example.screening.plan, example.source.source_id
        )["state"]
        == "excluded"
    )


@pytest.mark.parametrize("state", ["running", "not_applicable"])
def test_excluded_source_waits_for_worker_and_retains_review_evidence(
    tmp_path: Path, state: str
) -> None:
    sample = make_example(*setup(tmp_path, jpeg=True))
    selection = sample.finish(decision=sample.decision(empty=True))
    collection = sample.screening.collection
    video = sample.layout.artifact_path(sample.request.source.media)
    with pytest.raises(ValueError, match="completed screening worker"):
        collection.retire_excluded(sample.source.source_id)
    excluded_worker(sample, selection, state)
    if state != "not_applicable":
        with pytest.raises(ValueError, match="completed screening worker"):
            collection.retire_excluded(sample.source.source_id)
        assert video.is_file()
        return
    receipt = collection.retire_excluded(sample.source.source_id)
    assert not video.exists()
    assert sample.source.local_media is not None
    assert sample.layout.artifact_path(sample.source.local_media).is_file()
    assert collection.retire_excluded(sample.source.source_id) == receipt
    kept = {
        ref
        for p in StorageCatalog(sample.layout).snapshot().protections
        for ref in p.references
    }
    assert selection in kept and sample.request.source.media not in kept
    assert all(
        page.image in kept and sample.layout.artifact_path(page.image).is_file()
        for page in sample.detail.pages
    )
    assert collection.ledger.summary(collection.plan)["prepared_clips"] == 0
    from src.tasks.base.annotation.collection.restoration import RestorationReceipt

    restored = collection.restore_source(
        sample.source.source_id, attempt="restore-empty"
    )
    assert (
        read_document(sample.layout, restored, RestorationReceipt).status == "restored"
    )
    assert video.is_file()
    assert collection.ledger.summary(collection.plan)["prepared_clips"] == 0


def test_excluded_source_tampering_blocks_deletion(tmp_path: Path) -> None:
    sample = make_example(*setup(tmp_path, jpeg=True))
    selection = sample.finish(decision=sample.decision(empty=True))
    excluded_worker(sample, selection, "not_applicable")
    sample.layout.artifact_path(sample.detail.pages[0].image).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="size changed"):
        sample.screening.collection.retire_excluded(sample.source.source_id)
    assert sample.layout.artifact_path(sample.request.source.media).is_file()


def test_excluded_source_recovers_after_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.base.annotation.collection import retirement

    sample = make_example(*setup(tmp_path, jpeg=True))
    selected = sample.finish(decision=sample.decision(empty=True))
    excluded_worker(sample, selected, "not_applicable")
    original = retirement.write_document

    def crash(layout: AnnotationLayout, path: Path, value: object) -> ArtifactRef:
        if path.name == "retired.json":
            raise OSError("fixture crash after unlink")
        return original(layout, path, value)

    with monkeypatch.context() as patch:
        patch.setattr(retirement, "write_document", crash)
        with pytest.raises(OSError, match="fixture crash"):
            sample.screening.collection.retire_excluded(sample.source.source_id)
    assert not sample.layout.artifact_path(sample.request.source.media).exists()
    result = sample.screening.collection.retire_excluded(sample.source.source_id)
    assert sample.layout.artifact_path(result).is_file()
    controller = controller_for(sample)

    def no_screening(*args: object) -> None:
        pytest.fail(
            "retired source must not be screened or protected as live video again"
        )

    monkeypatch.setattr(controller, "_screen", no_screening)
    monkeypatch.setattr(controller, "operation", lambda *a, **k: {"state": "succeeded"})
    controller.cycle()


def test_preflight_excluded_source_keeps_explicit_failure(tmp_path: Path) -> None:
    layout, screening, source = setup(tmp_path, 3, jpeg=True)
    with pytest.raises(SourceExcluded, match="duration"):
        screening.prepare(source.source_id)
    row = screening.collection.ledger.source(screening.plan, source.source_id)
    selection = read_document(
        layout, ArtifactRef.model_validate_json(row["selection"]), SelectionReceipt
    )
    result = screening.collection.retire_excluded(source.source_id)
    assert layout.artifact_path(result).is_file()
    assert layout.artifact_path(selection.evidence).is_file()


def test_excluded_deletion_requires_explicit_policy(example: Example) -> None:
    example.finish(decision=example.decision(empty=True))
    with pytest.raises(ValueError, match="not enabled"):
        example.screening.collection.retire_excluded(example.source.source_id)


def test_source_hash_and_image_tampering_are_detected(example: Example) -> None:
    with pytest.raises(ValueError, match="different source"):
        example.finish(
            decision=example.decision().model_copy(update={"source_sha256": "f" * 64}),
            name="bad-source",
        )
    image = example.layout.artifact_path(example.detail.pages[0].image)
    image.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="size changed"):
        example.finish(name="bad-image")


def test_short_source_is_reasoned_exclusion(tmp_path: Path) -> None:
    layout, screening, source = setup(tmp_path, 3)
    with pytest.raises(SourceExcluded, match="duration"):
        screening.prepare(source.source_id)
    row = screening.collection.ledger.source(screening.plan, source.source_id)
    assert row["state"] == "excluded"
    selection = read_document(
        layout, ArtifactRef.model_validate_json(row["selection"]), SelectionReceipt
    )
    assert selection.windows == () and "preflight" in (selection.shortage_reason or "")


def test_decision_overlap_and_preview_clock_are_rejected(example: Example) -> None:
    decision = example.decision()
    overlapping = decision.model_copy(
        update={"status": "accepted", "clips": decision.clips * 2}
    )
    with pytest.raises(ValueError, match="nonoverlapping"):
        SourceDecision.model_validate_json(overlapping.canonical_bytes())
    page = example.detail.pages[0]
    sample = page.samples[0].model_copy(update={"seconds": 0.2})
    corrupted_page = page.model_copy(update={"samples": (sample, *page.samples[1:])})
    preview = example.detail.model_copy(
        update={"pages": (corrupted_page, *example.detail.pages[1:])}
    )
    with pytest.raises(ValueError, match="source clock"):
        PreviewReceipt.model_validate_json(preview.canonical_bytes())


def test_wrong_presentation_request_and_coarse_evidence_fail(example: Example) -> None:
    directory = attempt_directory(example.layout, example.request)
    result = write_document(
        example.layout, directory / "work" / "result.json", example.decision()
    )
    events = write_asset(
        example.layout, directory / "test.events", b"synthetic fixture"
    )
    presentation = write_document(
        example.layout,
        directory / "wrong-presentation.json",
        PresentedImages(
            request_digest="d" * 64,
            events=events,
            images=(),
        ),
    )
    with pytest.raises(ValueError, match="another request"):
        example.screening.finalize(
            example.request_ref, result, presentation, (example.detail_ref,)
        )
    overview = read_document(example.layout, example.request.overview, PreviewReceipt)
    decision = example.decision()
    clip = decision.clips[0].model_copy(
        update={"evidence_images": (overview.pages[0].image.path,)}
    )
    with pytest.raises(ValueError, match="whole window"):
        example.finish(
            decision=decision.model_copy(update={"clips": (clip,)}), name="coarse-only"
        )


def test_cli_boundary_rejects_relative_and_external_request_paths(
    tmp_path: Path,
) -> None:
    from src.tasks.base.annotation.screening.__main__ import PATH_BOUNDARY
    from src.utils.configuration import PathContractError

    layout = AnnotationLayout.testing(tmp_path / "annotation")
    request = layout.path("campaigns", "fixture", "request.json")
    request.parent.mkdir(parents=True)
    request.write_text("{}")
    resolved = PATH_BOUNDARY.validate({"request": request}, resolver=layout.resolver)
    assert resolved.declared("request").path == request
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    for candidate in (Path("relative.json"), outside):
        with pytest.raises(PathContractError):
            PATH_BOUNDARY.validate({"request": candidate}, resolver=layout.resolver)


def test_operation_cli_cannot_bypass_accounted_stage(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.annotation.operations import execute

    monkeypatch.delenv("TENNIS_ANNOTATION_STAGE_OPERATION", raising=False)
    with pytest.raises(ValueError, match="resource-accounted stage"):
        execute(example.layout, example.request_ref)


@pytest.mark.parametrize(
    "cut", ["operation_receipt", "stage_exit", "failed_exit", "missing_result"]
)
def test_preview_requires_latest_receipts_and_explicit_prediction_recovery(
    example: Example, monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    from src.tasks.annotation import operations

    controller = controller_for(example)
    example.finish()
    prepared = controller.collection.prepare(example.source.source_id)
    source = controller.collection.ledger.source(
        controller.plan, example.source.source_id
    )
    for operation, result in (
        (
            AcquireOperation(source_id=example.source.source_id),
            ArtifactRef.model_validate_json(source["acquisition"]),
        ),
        (
            ScreenOperation(source_id=example.source.source_id),
            example.request.prepared_input,
        ),
        (PrepareOperation(source_id=example.source.source_id), prepared),
    ):
        record_stage(
            controller,
            OperationInput(plan=controller.runtime.plan, operation=operation),
            results=(result,),
            exited=True,
        )
    clips = read_document(example.layout, prepared, PreparationReceipt).clips

    class SyntheticPredictionAdapter:
        task = "ball"
        produced = 0

        def produce(
            self,
            layout: AnnotationLayout,
            context: PredictionContext,
            manifest: ClipManifest,
            directory: Path,
        ) -> ArtifactRef:
            self.produced += 1
            return write_asset(
                layout, directory / "prediction.json", b"synthetic prediction"
            )

        def validate(
            self,
            layout: AnnotationLayout,
            context: PredictionContext,
            manifest: ClipManifest,
            result: ArtifactRef,
        ) -> None:
            assert layout.artifact_path(result).read_bytes() == b"synthetic prediction"

    adapter = SyntheticPredictionAdapter()
    monkeypatch.setattr(
        "src.tasks.ball_detection.annotation.inference.BallPredictionAdapter",
        lambda: adapter,
    )
    data = OperationInput(
        plan=controller.runtime.plan,
        operation=PredictOperation(task="ball", clips=clips),
    )
    reference = record_stage(controller, data)
    monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", reference.digest)

    def interrupt(layout: AnnotationLayout, path: Path, value: Any) -> ArtifactRef:
        if path.name == "result.json":
            raise RuntimeError("interrupted after prediction commit")
        return write_document(layout, path, value)

    if cut in {"operation_receipt", "missing_result"}:
        with monkeypatch.context() as patch:
            patch.setattr(operations, "write_document", interrupt)
            with pytest.raises(RuntimeError, match="after prediction commit"):
                operations.execute(example.layout, reference)
    else:
        operations.execute(example.layout, reference)
    if cut == "failed_exit":
        record_stage(controller, data, exited=True, failed=True)
    elif cut == "missing_result":
        record_stage(controller, data, exited=True)
    # A terminal queue entry without StageExit represents an unrecovered supervisor.
    monkeypatch.setattr(
        "src.tasks.base.annotation.execution.queue.queue_state",
        lambda config, ref: {"state": "interrupted", "reason": "no completion receipt"},
    )
    restarted = Controller(example.layout, controller.runtime)
    status = restarted.status()
    assert status["task_states"] == {"predicted": 1}
    assert status["state"] == "blocked"
    assert status["failures"]
    # Explicit new attempt reads and validates the immutable prediction without inference.
    record_stage(restarted, data, attempt=9, exited=True, failed=True)
    recovery = record_stage(restarted, data, attempt=10)
    monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", recovery.digest)
    operations.execute(example.layout, recovery)
    assert adapter.produced == 1
    record_stage(restarted, data, attempt=10, exited=True)
    assert restarted.status()["state"] == "preview_ready"
    assert not restarted.status()["failures"]
    receipt = read_document(
        example.layout,
        annotation_reference(
            example.layout,
            example.layout.artifact_path(recovery).parent / "result.json",
        ),
        OperationReceipt,
    )
    prediction = read_document(example.layout, receipt.results[0], PredictionReceipt)
    example.layout.artifact_path(prediction.prediction.artifact).write_bytes(
        b"tampered"
    )
    assert restarted.status()["state"] == "blocked"


@pytest.mark.parametrize("outcome", ["unavailable", "different_content"])
def test_unsuccessful_restore_keeps_controller_ready_with_retained_jpegs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from src.tasks.base.annotation.collection import restoration

    layout, screening, source = setup(tmp_path, jpeg=True, acquire=False)
    controller = create_controller(layout, screening.plan)
    run_source_operation(
        controller,
        OperationInput(
            plan=controller.runtime.plan,
            operation=AcquireOperation(source_id=source.source_id),
        ),
        monkeypatch,
    )
    example = make_example(layout, screening, source)
    finish_preview(controller, example)
    assert controller.status()["state"] == "preview_ready"
    prepared = controller.collection.prepare(source.source_id)
    calls = 0
    return_original = False

    def stage(candidate, config, staging, layout):
        nonlocal calls
        calls += 1
        if not return_original and outcome == "unavailable":
            raise FileNotFoundError("synthetic unavailable source")
        media = staging / "media"
        media.write_bytes(
            layout.artifact_path(candidate.local_media).read_bytes()
            if return_original else b"different source content"
        )
        return media

    monkeypatch.setattr(restoration, "stage_source", stage)
    data = OperationInput(
        plan=controller.runtime.plan,
        operation=RestoreSourceOperation(source_id=source.source_id, attempt="first"),
    )
    result = run_source_operation(controller, data, monkeypatch)
    assert result.status == "not_applicable"
    receipt = read_document(layout, result.results[0], restoration.RestorationReceipt)
    assert receipt.status == outcome
    assert result.reason == receipt.reason
    assert calls == 1
    assert not layout.artifact_path(example.request.source.media).exists()
    restarted = Controller(layout, controller.runtime)
    for _ in range(2):
        status = restarted.status()
        assert status["state"] == "preview_ready", status["failures"]
        assert not status["failures"]
        assert restarted.collection.prepare(source.source_id) == prepared
        assert run_source_operation(restarted, data, monkeypatch) == result
    assert calls == 1

    # An explicit later success must not invalidate either earlier terminal failure.
    return_original = True
    restored = run_source_operation(
        restarted,
        OperationInput(
            plan=controller.runtime.plan,
            operation=RestoreSourceOperation(source_id=source.source_id, attempt="second"),
        ),
        monkeypatch,
    )
    assert restored.status == "complete"
    assert calls == 2
    assert restarted.status()["state"] == "preview_ready"
    assert run_source_operation(restarted, data, monkeypatch) == result
    assert restarted.collection.prepare(source.source_id) == prepared
    # A further explicit attempt sees the restored blob, so no download is needed.
    existing = run_source_operation(
        restarted,
        OperationInput(
            plan=controller.runtime.plan,
            operation=RestoreSourceOperation(source_id=source.source_id, attempt="existing"),
        ),
        monkeypatch,
    )
    assert existing.status == "complete"
    assert read_document(
        layout, existing.results[0], restoration.RestorationReceipt
    ).downloaded is None
    assert calls == 2
    assert restarted.status()["state"] == "preview_ready"
