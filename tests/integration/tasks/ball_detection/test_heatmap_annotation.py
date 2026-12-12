from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from omegaconf import OmegaConf

from src.tasks.ball_detection.annotation.contracts import (
    ConvNeXtCheckpointSpec,
    read_predictions,
    read_settings,
)
from src.tasks.ball_detection.annotation.defaults import pin_scene_defaults
from src.tasks.ball_detection.annotation.inference import BallPredictionAdapter
from src.tasks.ball_detection.annotation.preview import preview_drawings
from src.tasks.ball_detection.annotation.review.contracts import (
    BallEdits,
    BallTeacherMask,
    ConfirmAbsence,
)
from src.tasks.ball_detection.annotation.review.validation import teacher_rows
from src.tasks.ball_detection.annotation.review.worker import (
    BallRowPage,
)
from src.tasks.ball_detection.model_io.factory import build_ball_detection_pair
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_document,
)
from src.tasks.base.annotation.contracts import AdoptionReceipt, FrameRange, ModelRef
from src.tasks.base.annotation.handoff import read_handoff
from src.tasks.base.annotation.images import read_rendered
from src.tasks.base.annotation.images.contracts import Crop, Point
from src.tasks.base.annotation.media import decode_clip
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.predictions import PredictionReceipt, Predictions
from src.tasks.base.annotation.workers.contracts import Launch
from src.tasks.base.annotation.workers.review.contracts import (
    HandoffRequest,
    RowsRequest,
)
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.ball_detection.annotation import Environment
from tests.support.tasks.ball_detection.heatmap_annotation import (
    SpyPredictor,
    checkpoint_spec,
    inference,
)
from tests.support.tasks.ball_detection.review_worker import ReviewSession


def test_default_task_pins_the_deployed_scene_checkpoint(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "a")
    registry = yaml.safe_load(
        (PROJECT_ROOT / "knowledge/registry/deployments.yaml").read_text()
    )
    deployed = next(
        item["value"]
        for item in registry["deployments"]
        if item["key"] == "ball_detection.checkpoint"
    )
    checkpoint = tmp_path / "ckpt" / deployed
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"pinned checkpoint bytes")
    model, ref = pin_scene_defaults(
        layout, device="cpu", decode="opencv_jpeg_rgb24_native"
    )
    assert model.inference_weights.role == "checkpoint"
    assert model.inference_weights.path == deployed
    spec, config = read_settings(layout, model, ref, jpeg=True)
    assert (spec.input_channels, spec.num_frames, spec.image_size) == (2, 8, (288, 512))
    assert spec.normalize_imagenet and not spec.checkpoint_weights_only
    assert (
        config.stride == 4 and config.score_threshold == 0.5 and config.subpixel_refine
    )
    assert (model, ref) == pin_scene_defaults(
        layout, device="cpu", decode="opencv_jpeg_rgb24_native"
    )
    checkpoint.write_bytes(b"different checkpoint")
    changed, _ = pin_scene_defaults(
        layout, device="cpu", decode="opencv_jpeg_rgb24_native"
    )
    assert changed.inference_weights.digest != model.inference_weights.digest


def tiny_checkpoint(
    layout: AnnotationLayout,
    spec: ConvNeXtCheckpointSpec,
    *,
    constant_logit: float | None = None,
) -> ModelRef:
    model = yaml.safe_load(
        (
            PROJECT_ROOT / "src/tasks/ball_detection/configs/model/conv_next_unet.yaml"
        ).read_text()
    )
    model.update(dims=[4, 8, 16, 32], depth=1, num_frames=8)
    config = dict(
        model=model,
        data=dict(
            image_size=[32, 48],
            augmentation=dict(
                normalize_imagenet=dict(
                    enabled=True, mean=[0.1, 0.4, 0.7], std=[0.3, 0.5, 0.2]
                )
            ),
        ),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        pair = build_ball_detection_pair(OmegaConf.create(config))
    if constant_logit is not None:
        with torch.no_grad():
            pair.model.final_conv.weight.zero_()
            pair.model.final_conv.bias.fill_(constant_logit)
    directory = layout.path("models", "fixture")
    configuration = write_document(layout, directory / "spec.json", spec)
    path = directory / "model.ckpt"
    torch.save(
        dict(
            hyper_parameters=dict(config=config),
            state_dict={
                f"model.{key}": value for key, value in pair.model.state_dict().items()
            },
        ),
        path,
    )
    weights = annotation_reference(layout, path)
    return ModelRef(
        task="ball",
        version="tiny",
        configuration=configuration,
        training_weights=weights,
        inference_weights=weights,
    )


def test_fp32_proposals_ignore_outer_bfloat16_autocast(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "a")
    model = tiny_checkpoint(layout, checkpoint_spec(), constant_logit=-0.001)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        env = Environment(
            layout.root,
            model=model,
            prediction_adapter=BallPredictionAdapter(),
            frame_count=8,
        )
        assert torch.is_autocast_enabled("cpu")
    service = Predictions(layout, env.plan)
    assert (
        service.run(env.manifest_ref, BallPredictionAdapter()) == env.context.prediction
    )
    receipt = service.require_completed(env.context.prediction, BallPredictionAdapter())
    doc = read_predictions(layout, receipt.prediction.artifact)
    # sigmoid(-0.001) rounds to the 0.5 inclusion threshold in bfloat16.
    assert [row.score for row in doc.rows] == pytest.approx([0.49975000] * 8, abs=1e-7)
    assert all(row.presence == "absent" for row in doc.rows)
    assert preview_drawings(layout, receipt, (0, 7)) == ((), ())


def test_tiny_convnext_jpeg_to_native_proposals_resume_and_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.ball_detection.inference import BallDetectionPredictor
    from src.utils.video import BgrToTensorTransform

    layout = AnnotationLayout.testing(tmp_path / "a")
    model = tiny_checkpoint(layout, checkpoint_spec())
    calls = []
    original = BallDetectionPredictor.predict

    def record(self, images, **kwargs):
        prediction = original(self, images, **kwargs)
        calls.append((images, prediction))
        return prediction

    monkeypatch.setattr(BallDetectionPredictor, "predict", record)
    session = ReviewSession(
        layout.root,
        model=model,
        inference_config=inference(jpeg=True),
        prediction_adapter=BallPredictionAdapter(),
        jpeg=True,
        frame_count=9,
    )
    env = session.env

    def forbidden_load(*args):
        pytest.fail("a completed prediction must not load a model")

    monkeypatch.setattr(
        "src.tasks.ball_detection.annotation.inference.load_predictor", forbidden_load
    )
    service = Predictions(layout, env.plan)
    assert (
        service.run(env.manifest_ref, BallPredictionAdapter()) == env.context.prediction
    )
    receipt = service.require_completed(env.context.prediction, BallPredictionAdapter())
    doc = read_predictions(layout, receipt.prediction.artifact)
    assert len(calls) == 2 and len(doc.rows) == 9
    transform = BgrToTensorTransform(image_size=(32, 48), normalize_imagenet=False)
    images = torch.stack(
        [
            transform(frame.to_ndarray(format="bgr24"))
            for frame in decode_clip(
                layout.artifact_path(env.manifest.media), env.manifest, 0, 9
            )
        ]
    )
    for start, (batch, _) in enumerate(calls):
        torch.testing.assert_close(batch[0], images[start : start + 8], rtol=0, atol=0)
    for index, row in enumerate(doc.rows):
        # With centres 3.5 and 4.5, the tie at frame 4 goes to the first window.
        start = int(index > 4)
        heatmap = calls[start][1].heatmaps[0, index - start]
        height, width = heatmap.shape
        y, x = divmod(int(heatmap.argmax()), width)
        assert (row.x, row.y) == pytest.approx(
            (x * 63 / (width - 1), y * 31 / (height - 1))
        )
        assert row.score == pytest.approx(float(heatmap.max()))
        assert row.presence == ("present" if row.score >= 0.5 else "absent")
        assert row.source_pts == env.manifest.frames[index].source_pts
    page = session.services.rows(
        layout,
        env.context,
        env.manifest,
        RowsRequest(expected_revision=env.head(), scope=FrameRange(start=1, stop=8)),
    )
    assert page.predictions == doc.rows[1:8]
    assert all(row.heatmap == "ignore" for row in teacher_rows(env.labels()))
    assert preview_drawings(layout, receipt, (1, 8)) == tuple(
        (Point(x=row.x, y=row.y),) if row.score >= 0.5 else ()
        for row in (doc.rows[1], doc.rows[8])
    )
    assert len(calls) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"num_frames": 6},
        {"image_size": (48, 32)},
        {"normalize_imagenet": False},
    ],
)
def test_restore_rejects_mismatched_input_spec(
    tmp_path: Path, change: dict[str, object]
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "a")
    model = tiny_checkpoint(layout, checkpoint_spec().model_copy(update=change))
    with pytest.raises(ValueError, match="frozen model/input spec"):
        Environment(
            layout.root,
            model=model,
            prediction_adapter=BallPredictionAdapter(),
            frame_count=8,
        )
    assert not list(layout.root.rglob("heatmap.json"))


@pytest.mark.parametrize("shown", [False, True])
def test_heatmap_absence_review_images_correction_and_proven_teacher_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shown: bool
) -> None:
    monkeypatch.setattr(
        "src.tasks.ball_detection.annotation.inference.load_predictor", SpyPredictor
    )
    session = ReviewSession(
        tmp_path / "a",
        inference_config=inference(),
        prediction_adapter=BallPredictionAdapter(),
    )
    env = session.env
    proposal_receipt = read_document(
        env.layout, env.context.prediction, PredictionReceipt
    )
    original = env.layout.artifact_path(
        proposal_receipt.prediction.artifact
    ).read_bytes()
    launch = read_document(env.layout, env.actor, Launch)
    prompt = env.layout.artifact_path(launch.prepared.prompt).read_text()
    assert "Predicted absence" in prompt and "full frame" in prompt
    handoff = read_handoff(
        env.layout,
        session.call(
            "review_handoff", HandoffRequest(scope=FrameRange(start=1, stop=4))
        ),
    )
    assert "prediction=absent_unreviewed" in handoff.content.rows[0].detail
    page = read_document(
        env.layout,
        session.call(
            "review_rows",
            RowsRequest(
                expected_revision=env.head(), scope=FrameRange(start=1, stop=3)
            ),
        ),
        BallRowPage,
    )
    assert [row.presence for row in page.predictions] == ["absent", "present"]
    assert all(frame.decision.presence == "unknown" for frame in page.rows)
    assert all(row.heatmap == "ignore" for row in teacher_rows(env.labels()))
    image = session.image(1, 2, 3, drawing="prediction")
    request, rendered = read_rendered(env.layout, image)
    assert request.tiles[0].drawings == request.tiles[2].drawings == ()
    assert len(request.tiles[1].drawings) == 1
    assert rendered.tiles[0].source_pts == env.manifest.frames[1].source_pts
    assert env.labels().frames[1].decision.reviewed is False
    # A mixed batch cannot silently convert absent rows into visible positives.
    before = env.head()
    with pytest.raises(ValueError, match="predicted absence"):
        session.confirm(image, 1, 3)
    assert env.head() == before
    crop = env.page((1,), crop=Crop(left=0, top=0, right=32, bottom=32))
    with pytest.raises(ValueError, match="full-frame"):
        env.apply(
            BallEdits(
                operations=(
                    ConfirmAbsence(
                        scope=FrameRange(start=1, stop=2),
                        out_of_frame_tracks=(),
                        evidence=(crop.sha256,),
                    ),
                ),
                images=(crop,),
            )
        )
    # A false negative can be corrected from pixels; absence remains only a proposal.
    from src.tasks.ball_detection.annotation.review.contracts import BallObservation

    env.apply(
        BallEdits(
            operations=(
                ConfirmAbsence(
                    scope=FrameRange(start=1, stop=2),
                    out_of_frame_tracks=(),
                    evidence=(image.sha256,),
                ),
                env.replace(
                    3,
                    image,
                    observations=(
                        BallObservation(
                            track_id="ball",
                            state="visible",
                            center=(24.0, 12.0),
                            origin="manual",
                        ),
                    ),
                ),
            ),
            images=(image,),
        )
    )
    session.confirm(image, 2, 3)
    mask = teacher_rows(env.labels())
    assert [mask[i].heatmap for i in (1, 2, 3, 5)] == [
        "negative",
        "positive",
        "positive",
        "ignore",
    ]
    assert mask[1].coordinate_track is None and mask[5].coordinate_track is None
    report = session.evidence(shown=(image,) if shown else ())
    if not shown:
        with pytest.raises(ValueError, match="not actually shown"):
            session.finish(report)
        return
    outcome = session.finish(report)
    assert outcome.status == "complete" and outcome.adoption is not None
    receipt = read_document(env.layout, outcome.adoption, AdoptionReceipt)
    assert read_document(env.layout, receipt.teacher_mask, BallTeacherMask).rows == mask
    assert (
        env.layout.artifact_path(proposal_receipt.prediction.artifact).read_bytes()
        == original
    )
