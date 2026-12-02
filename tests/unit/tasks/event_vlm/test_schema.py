from contextlib import nullcontext
from datetime import UTC, datetime
from fractions import Fraction

import pytest
from pydantic import ValidationError

from src.tasks.event_vlm.inputs import (
    InputSettings,
    derive_input,
    validate_prediction,
    validate_teacher,
)
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    ExcludedContact,
    FrameClock,
    GroundTruth,
    Observation,
    Prediction,
    TargetView,
    Teacher,
    UpstreamPeak,
    Window,
    WindowView,
)

DIGEST = "1" * 64
FPS = (60_000, 1_001)


def _candidate_and_window() -> tuple[Candidate, Window]:
    source = FrameClock(time_base=(1, 60_000), first_pts=7_000, pts_step=1_001)
    encoded = FrameClock(time_base=(1, 60_000), first_pts=0, pts_step=1_001)
    label = GroundTruth(
        event_id="e002",
        original_frame=20,
        kind="shot",
        subtype="serve_underhand",
        annotation_status="certain",
    )
    candidate = Candidate(
        clip_id="original/clip",
        candidate_id="original/clip/oracle_gt/e002",
        split="train",
        source="oracle_gt",
        original_frame=20,
        original_fps=FPS,
        camera_views=(TargetView(camera_id="cam1", pts=27_020, time_base=(1, 60_000)),),
        ground_truth=label,
    )
    window = Window(
        clip_id=candidate.clip_id,
        candidate_id=candidate.candidate_id,
        split="train",
        original_fps=FPS,
        clip_frames=65,
        source_start=0,
        source_stop=40,
        target_frame=20,
        camera_views=(
            WindowView(
                camera_id="cam1",
                source=Asset(path="source.mp4", sha256=DIGEST),
                video=Asset(path="window.mp4", sha256=DIGEST),
                source_clock=source,
                window_clock=encoded,
                size=(1920, 1080),
            ),
        ),
    )
    return candidate, window


def test_json_round_trip_binds_window_to_original_candidate_pts() -> None:
    candidate, window = _candidate_and_window()
    reloaded = Candidate.model_validate_json(candidate.model_dump_json())
    restored = Window.model_validate_json(window.model_dump_json())
    assert restored == window
    assert reloaded == candidate
    restored.require_candidate(reloaded)
    assert restored.camera_views[0].window_clock.pts(20) == 20_020
    assert restored.camera_views[0].source_clock.pts(34) == 41_034
    wrong = reloaded.model_copy(
        update={
            "camera_views": (
                TargetView(camera_id="cam1", pts=20_020, time_base=(1, 60_000)),
            )
        }
    )
    with pytest.raises(ValueError, match="views or PTS disagree"):
        restored.require_candidate(wrong)
    with pytest.raises(ValidationError, match="schema_version"):
        Window.model_validate_json(
            window.model_dump_json().replace("window.v1", "window.v2")
        )


@pytest.mark.parametrize(
    ("status", "kind", "subtype"),
    [
        ("resolved", "net", "serve_underhand"),
        ("resolved", "unknown", None),
        ("no_event", "unknown", "unknown"),
        ("unresolved", "shot", "smash"),
    ],
)
def test_contact_status_and_label_pair_are_validated(
    status: str, kind: str, subtype: str | None
) -> None:
    with pytest.raises(ValidationError, match="kind|subtype"):
        Prediction.model_validate(
            {
                "candidate_id": "candidate",
                "target_frame": 9,
                "input_sha256": DIGEST,
                "status": status,
                "kind": kind,
                "subtype": subtype,
                "rationale": "A distinction",
            }
        )


def test_resolved_unknown_remains_an_event_in_the_sparse_stream() -> None:
    candidate, window = _candidate_and_window()
    shared = derive_input(
        window,
        InputSettings(before_s=0, after_s=0, sample_fps=(8, 1), camera_ids=("cam1",)),
    )
    prediction = Prediction(
        candidate_id=candidate.candidate_id,
        target_frame=20,
        input_sha256=shared.sha256,
        status="resolved",
        kind="unknown",
        subtype="unknown",
        rationale="Contact is visible",
    )
    assert Prediction.model_validate_json(prediction.model_dump_json()) == prediction
    validate_prediction(prediction, candidate, shared)
    with pytest.raises(ValueError, match="shared VLM input hash"):
        validate_prediction(
            prediction.model_copy(update={"input_sha256": DIGEST}), candidate, shared
        )
    event = prediction.stream_event(candidate)
    assert event is not None
    assert event["kind"] == "unknown"
    assert event["frame"] == 20
    assert event["time_s"] == pytest.approx(0.3336666667)
    absent = Prediction(
        candidate_id=candidate.candidate_id,
        target_frame=20,
        input_sha256=DIGEST,
        status="no_event",
        rationale="The ball does not make contact",
    )
    assert absent.stream_event(candidate) is None
    shifted = prediction.model_copy(update={"target_frame": 21})
    with pytest.raises(ValueError, match="identity and frame"):
        shifted.stream_event(candidate)


def test_upstream_tp_cannot_claim_a_gt_beyond_two_frames() -> None:
    candidate, _ = _candidate_and_window()
    payload = candidate.model_dump()
    payload.update(
        source="upstream_pred",
        match="tp",
        upstream=UpstreamPeak(kind="shot", score=0.75).model_dump(),
        original_frame=23,
    )
    with pytest.raises(ValidationError, match="GT frame distance"):
        Candidate.model_validate(payload)


def test_window_derivation_anchors_the_target_and_bounds_context() -> None:
    _, window = _candidate_and_window()
    settings = InputSettings(
        before_s=0.5, after_s=0.25, sample_fps=(8, 1), camera_ids=("cam1",)
    )
    plan = derive_input(window, settings)
    assert plan.source_frames == (5, 13, 20, 27)
    assert plan.relative_time(13) == Fraction(-7_007, 60_000)
    assert plan.sha256 == derive_input(window, settings).sha256
    with pytest.raises(ValueError, match="context exceeds"):
        derive_input(window, settings.model_copy(update={"after_s": 1.0}))
    with pytest.raises(ValueError, match="FPS cannot exceed"):
        derive_input(window, settings.model_copy(update={"sample_fps": (60, 1)}))
    with pytest.raises(ValueError, match="distinct views"):
        derive_input(
            window, settings.model_copy(update={"camera_ids": ("cam1", "cam1")})
        )


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        (None, None),
        ("order", "Temporal order"),
        ("clock", "outside its declared input"),
        ("aux_observation", "observations, temporal order and evidence"),
        ("val", "requires the train split"),
    ],
)
def test_teacher_bound_to_the_shared_input_and_split(
    issue: str | None, message: str | None
) -> None:
    candidate, window = _candidate_and_window()
    if issue == "val":
        candidate = candidate.model_copy(update={"split": "val"})
        window = window.model_copy(update={"split": "val"})
    settings = InputSettings(
        before_s=0.5, after_s=0.25, sample_fps=(8, 1), camera_ids=("cam1",)
    )
    shared = derive_input(window, settings)
    extra = derive_input(
        window,
        settings.model_copy(update={"sample_fps": FPS, "context": "teacher_only"}),
    )
    observations = (
        Observation(
            observation_id="baseline",
            relative_frame=-7,
            relative_time_s=-0.12
            if issue == "clock"
            else float(Fraction(-7_007, 60_000)),
            camera_id="cam1",
            text="The player stands at the baseline.",
        ),
        Observation(
            observation_id="swing",
            relative_frame=1 if issue == "aux_observation" else 0,
            relative_time_s=float(Fraction(1_001, 60_000))
            if issue == "aux_observation"
            else 0.0,
            camera_id="cam1",
            context="teacher_only" if issue == "aux_observation" else "shared",
            text="The racket continues below shoulder level.",
        ),
    )
    with pytest.raises(ValueError, match=message) if message else nullcontext():
        teacher = Teacher(
            status="resolved",
            kind="shot",
            subtype="serve_underhand",
            rationale="Underhand delivery",
            candidate_id=candidate.candidate_id,
            split=candidate.split,
            observations=observations,
            temporal_order=("swing", "baseline")
            if issue == "order"
            else ("baseline", "swing"),
            evidence=("baseline",),
            teacher_model="teacher",
            teacher_model_version="example-revision",
            prompt_sha256=DIGEST,
            input_sha256=shared.sha256,
            teacher_context_sha256=extra.sha256,
            generated_at=datetime(2026, 1, 1, tzinfo=UTC),
            input_tokens=20,
            output_tokens=8,
            elapsed_s=1.5,
            label_source="oracle_gt",
            label_conditioned=True,
            audit_status="accepted",
            audit_reason="Audited sample",
        )
        restored = Teacher.model_validate_json(teacher.model_dump_json())
        assert restored == teacher
        if issue == "aux_observation":
            validate_teacher(restored, candidate, shared, extra)
        validate_teacher(restored, candidate, shared, extra, for_training=True)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("confirmed_serve_no_event", "agree with the candidate GT"),
        ("uncertain_volley_resolved", "Uncertain GT requires an unresolved teacher"),
        ("outside_point_bounce_no_event", "requires confirmed GT or a covered FP"),
        ("other_kind_near_exclusion", "requires confirmed GT or a covered FP"),
        ("covered_fp_no_event", None),
    ],
)
def test_training_teacher_requires_a_label_consistent_with_contact_evidence(
    case: str, message: str | None
) -> None:
    original, window = _candidate_and_window()
    teacher_label = {"status": "no_event", "kind": None, "subtype": None}
    extra_fields: dict[str, object] = {}
    if case == "confirmed_serve_no_event":
        clip, frame, token = "clip_000", 132, "oracle_gt/e001"
        label_data = ("e001", "shot", "serve_overhead", "certain")
    elif case == "uncertain_volley_resolved":
        clip, frame, token = "clip_067", 421, "oracle_gt/e008"
        label_data = ("e008", "shot", "volley_forehand", "uncertain")
        teacher_label = {
            "status": "resolved",
            "kind": "shot",
            "subtype": "volley_forehand",
        }
    elif case == "outside_point_bounce_no_event":
        clip, frame, token = "clip_000", 348, "upstream_pred/348-bounce"
        label_data = None
        extra_fields = {
            "ignored_reason": "excluded_v4_contact",
            "excluded_event_id": "e008",
            "nearby_excluded_contacts": (
                ExcludedContact(event_id="e008", original_frame=349, old_kind="bounce"),
            ),
        }
    else:
        clip, frame, token = "clip_011", 1078, "upstream_pred/1078-shot"
        label_data = None
        if case == "other_kind_near_exclusion":
            extra_fields["nearby_excluded_contacts"] = (
                ExcludedContact(event_id="e028", original_frame=1077, old_kind="net"),
            )
    clip_id = f"video_000/{clip}"
    candidate_id = f"{clip_id}/{token}"
    source_clock = window.camera_views[0].source_clock
    payload = {
        **original.model_dump(),
        "clip_id": clip_id,
        "candidate_id": candidate_id,
        "original_frame": frame,
        "camera_views": (
            TargetView(
                camera_id="cam1",
                pts=source_clock.pts(frame),
                time_base=source_clock.time_base,
            ),
        ),
        "annotation_coverage": True,
    }
    if label_data is not None:
        event_id, kind, subtype, status = label_data
        payload["ground_truth"] = GroundTruth(
            event_id=event_id,
            original_frame=frame,
            kind=kind,
            subtype=subtype,
            annotation_status=status,
        )
    else:
        payload.update(
            source="upstream_pred",
            ground_truth=None,
            score_clip_outcome="fp",
            upstream=UpstreamPeak(kind=token.split("-")[1], coverage=True, score=0.8),
            match="unscored" if "ignored_reason" in extra_fields else "fp",
            **extra_fields,
        )
    candidate = Candidate.model_validate(payload)
    window = window.model_copy(
        update={
            "clip_id": clip_id,
            "candidate_id": candidate_id,
            "target_frame": frame,
            "source_start": frame,
            "source_stop": frame + 1,
            "clip_frames": frame + 2,
        }
    )
    shared = derive_input(
        window,
        InputSettings(
            before_s=0.0, after_s=0.0, sample_fps=(8, 1), camera_ids=("cam1",)
        ),
    )
    teacher = Teacher.model_validate(
        {
            **teacher_label,
            "rationale": "An audited interpretation of the target.",
            "candidate_id": candidate_id,
            "split": "train",
            "prompt_sha256": DIGEST,
            "input_sha256": shared.sha256,
            "teacher_model": "teacher",
            "teacher_model_version": "v1",
            "generated_at": datetime(2026, 1, 1, tzinfo=UTC),
            "input_tokens": 30,
            "output_tokens": 10,
            "elapsed_s": 1.0,
            "label_source": candidate.source,
            "label_conditioned": True,
            "audit_status": "accepted",
            "audit_reason": "Audited sample",
            "observations": (
                Observation(
                    observation_id="target",
                    relative_frame=0,
                    relative_time_s=0.0,
                    camera_id="cam1",
                    text="The target frame is visible.",
                ),
            ),
            "temporal_order": ("target",),
            "evidence": ("target",),
        }
    )
    validate_teacher(teacher, candidate, shared)
    with pytest.raises(ValueError, match=message) if message else nullcontext():
        validate_teacher(teacher, candidate, shared, for_training=True)
