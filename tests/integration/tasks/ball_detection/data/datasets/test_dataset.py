from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    _pixels,
    _rewrite_jsonl,
    _seal_fixture_change,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    meiji_3cam_root as meiji_3cam_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    meiji_4cam_root as meiji_4cam_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    tracknet_root as tracknet_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    web_root as web_root,
)
from tests.support.tasks.ball_detection.revision import fixed_revision as fixed_revision


def test_web_sample_preserves_order_and_empty_review(web_root: Path) -> None:
    dataset = BallDataset(web_root, "web")
    (metadata,) = dataset.split_clips("val")
    context, empty, outside = dataset.read_clip(metadata.clip_id)
    assert (
        context.dataset,
        context.recording_id,
        context.camera_id,
        context.split,
    ) == ("web", "source", None, "val")
    assert context.image_size == (13, 7)
    assert context.native_size == (26, 14)
    assert (context.pts, context.time_base, empty.pts) == (2, Fraction(1, 60), 8)
    assert (empty.source_frame_index, empty.source_pts, empty.source_time_base) == (
        72,
        112,
        Fraction(1, 120),
    )
    assert [point.track_id for point in context.balls] == ["b2", "b1"]
    assert context.balls[0].xy_image is None and context.balls[0].occluded
    assert context.balls[1].xy_image == (2.375, 3.25) and context.balls[
        1
    ].xy_native == (4.75, 6.5)
    assert not context.is_target and context.notes == "Context"
    assert context.events is None
    assert (
        empty.balls,
        empty.notes,
        empty.reviewed,
        empty.break_before,
        empty.absence_reason,
    ) == ((), "", True, True, None)
    assert (
        outside.balls[0].xy_image is None and outside.absence_reason == "out_of_frame"
    )
    assert empty.image.offset == context.image.length
    assert empty.image.read_bgr().shape == (7, 13, 3)
    assert empty.image.read_bgr()[2, 8].tolist() == [79, 79, 79]


def test_tracknet_csv_preserves_zero_vs_blank_and_old_border(
    tracknet_root: Path,
) -> None:
    dataset = BallDataset(tracknet_root, "tracknet")
    (metadata,) = dataset.clips
    assert (tracknet_root / metadata.annotation).read_text().splitlines()[1].split(
        ","
    ) == [
        "0",
        "0",
        "0000.jpg",
        "0",
        "0",
        "0",
        "",
        "",
        "",
        "",
        "unlabeled",
    ]
    invisible, hit = dataset.read_clip(metadata.clip_id)
    assert (
        invisible.balls,
        invisible.absence_reason,
        invisible.notes,
        invisible.reviewed,
    ) == ((), "not_visible", None, None)
    assert (hit.pts, hit.time_base, hit.event) == (1, Fraction(1, 30), "hit")
    (ball,) = hit.balls
    assert (ball.xy_native, ball.xy_image, ball.reported_visibility) == (
        (13.0, 4.0),
        (12.0, 4.0),
        2,
    )


def test_meiji_4cam_retains_offscreen_coordinates_sync_and_events(
    meiji_4cam_root: Path,
) -> None:
    dataset = BallDataset(meiji_4cam_root, "meiji")
    camera = dataset.read_clip("meiji/match_007/clip_001/cam2")
    sample = camera[0]
    (ball,) = sample.balls
    assert (ball.xy_native, ball.xy_image, ball.kind) == (
        (-1.5, 8.0),
        (-0.75, 4.0),
        "estimated",
    )
    assert (ball.reported_visibility, ball.confidence, sample.absence_reason) == (
        "out_of_frame",
        0.27,
        None,
    )
    assert (
        sample.pts,
        sample.annotation_pts,
        sample.annotation_time_seconds,
        sample.break_before,
    ) == (1001, None, 0.0, None)
    assert (sample.source_frame_index, sample.camera_id, sample.split) == (
        21,
        "cam2",
        "test",
    )
    assert camera.info is not None and camera.info.cameras[2].offset_sec == 2 / 3
    assert sample.events is not None
    assert [event.kind for event in sample.events] == ["bounce"]
    assert camera[1].events == ()
    assert camera.events is not None
    unrecorded, empty = camera.events.excluded_events
    assert unrecorded.reason == "Other court." and unrecorded.cameras_checked is None
    assert empty.cameras_checked == ()


def test_meiji_3cam_events_were_not_recorded(meiji_3cam_root: Path) -> None:
    dataset = BallDataset(meiji_3cam_root, "meiji")
    assert dataset.read_clip(dataset.clips[0].clip_id)[0].events is None


def test_digest_uses_relative_canonical_hash_list_and_catches_mutation(
    web_root: Path,
) -> None:
    dataset = BallDataset(web_root, "web")
    manifest = json.loads((web_root / "hashes.json").read_text())
    expected = [
        [
            path.relative_to(web_root).as_posix(),
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ]
        for path in sorted(web_root.rglob("*"))
        if path.is_file() and path.name != "hashes.json"
    ]
    digest = hashlib.sha256(
        json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    assert manifest == {"digest": digest, "files": expected}
    assert dataset.digest == digest
    dataset.verify()
    clip = dataset.read_clip(dataset.clips[0].clip_id)
    image = clip[0].image
    body = image.path.read_bytes()
    image.path.write_bytes(body[:10] + bytes([body[10] ^ 1]) + body[11:])
    with pytest.raises(ValueError, match="shard changed"):
        image.read_jpeg()
    reopened = BallDataset(web_root, "web", expected_digest=digest)
    with pytest.raises(ValueError, match="SHA-256"):
        reopened.verify()
    with pytest.raises(ValueError, match="expected digest"):
        BallDataset(web_root, "web", expected_digest="0" * 64)


def test_rejects_multiple_jpegs_in_one_range(tmp_path: Path, web_root: Path) -> None:
    dataset = BallDataset(web_root, "web")
    clip = dataset.read_clip(dataset.clips[0].clip_id)
    jpegs = [sample.image.read_jpeg() for sample in clip]
    ranges = [jpegs[0] + jpegs[1], jpegs[1], jpegs[2]]
    offsets = np.array(
        [0, len(ranges[0]), len(ranges[0]) + len(ranges[1])], dtype="<i8"
    )
    lengths = np.array([len(payload) for payload in ranges], dtype="<i8")
    shard = web_root / clip.metadata.shard
    shard.write_bytes(b"".join(ranges))
    assert np.array_equal(
        cv2.imdecode(np.frombuffer(ranges[0], np.uint8), 1), _pixels(31)
    )
    with (
        dataset_writer(tmp_path / "relinked", "web") as writer,
        pytest.raises(ValueError, match="one complete JPEG"),
    ):
        writer.link_clip(clip.metadata, clip.rows, shard, offsets, lengths)
    assert not (tmp_path / "relinked").exists()
    index = web_root / clip.metadata.image_index
    np.savez(index, offset=offsets, length=lengths)
    for changed in (shard, index):
        _seal_fixture_change(web_root, changed)
    reopened = BallDataset(web_root, "web")
    image = reopened.read_clip(clip.metadata.clip_id)[0].image
    with pytest.raises(ValueError, match="one complete JPEG"):
        image.read_jpeg()
    with pytest.raises(ValueError, match="one complete JPEG"):
        image.read_bgr()
    with pytest.raises(ValueError, match="one complete JPEG"):
        reopened.verify()


def test_4cam_selection_uses_sync_split_and_excludes_offscreen_reports(
    meiji_4cam_root: Path,
) -> None:
    from src.tasks.ball_detection.data.selection import (
        DatasetSpec,
        Selection,
        TrainingInputs,
    )
    from src.tasks.ball_detection.data.teacher import teacher

    spec = DatasetSpec(name="meiji", root=meiji_4cam_root.name, recording_kinds=["4cam"],
                       recording_ids=["match_007"])
    inputs = TrainingInputs(Selection(datasets=[spec], teacher="observed_only", source_weights=None),
                            meiji_4cam_root.parent.joinpath)
    assert [c.split for c in inputs.clips.values()] == ["test"]*4
    for key, selected in inputs.clips.items():
        assert selected.endpoints
        sample = inputs.read_clip(key)[0]
        result = teacher(sample, entry="temporal", policy=inputs.selection.teacher, endpoints=selected.endpoints,
                         pseudo_labels=selected.pseudo_labels)
        assert result.heatmap == "masked" and result.heatmap_weight == result.position_weight == 0


def test_4cam_endpoints_produce_positive_heatmaps_and_round_trip(meiji_4cam_root: Path) -> None:
    from hydra import compose, initialize_config_dir

    from src.tasks.ball_detection.data.augmentation.spatial import (
        BallDetectionAugmentation,
    )
    from src.tasks.ball_detection.data.datamodule import BallDataModule
    from src.tasks.ball_detection.visualization.preview.dataset import PreviewDataset
    from src.utils.paths import PROJECT_ROOT
    from tests.support.tasks.ball_detection.training_data import training_config

    root = meiji_4cam_root
    clip = BallDataset(root, "meiji").clips[0]
    path = root / clip.annotation
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    points = [(12.0, 6.0), (11.875, 5.9375)]
    for row, (x, y) in zip(rows, points, strict=True):
        row["point"].update(kind="observed", reported_visibility="visible",
                            xy_image=[x, y], xy_native=[2 * x, 2 * y])
    _rewrite_jsonl(root, path, rows)
    cfg = training_config(root.parent, names=("meiji",))
    cfg.data.datasets[0].root = root.name
    cfg.data.image_size = [4, 8]
    cfg.data.heatmap_size = [4, 8]
    cfg.data.sigma_ratio = 0.2
    module = BallDataModule(cfg)
    sample = module.create_dataset("test", augmentation=None)[0]
    assert sample["supervised"].all() and sample["visibility"][:, 0].all()
    assert (sample["heatmaps"][:, -1, -1] > 0.9).all()
    np.testing.assert_allclose(sample["coords"][:, 0], points)
    np.testing.assert_allclose(sample["candidate_reference"]["xy"], points)
    cfg.data.augmentation.horizontal_flip.enabled = True
    cfg.data.augmentation.horizontal_flip.prob = 1.0
    flip = BallDetectionAugmentation(cfg.data.augmentation)
    flipped = module.create_dataset("test", augmentation=flip)[0]
    np.testing.assert_allclose(flipped["coords"][:, 0], [(0., 6.), (0.125, 5.9375)])
    assert (flipped["heatmaps"][:, -1, 0] > 0.9).all()

    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"), version_base="1.3"
    ):
        preview = compose("preview_augmentation", overrides=[
            f"paths.data_root={root.parent}", "preview.dataset_dir=meiji", "preview.split=test",
            "model.num_frames=2", "data.image_size=[4,8]", "data.heatmap_size=[4,8]",
            "data.sigma_ratio=0.2",
        ])
    displayed = PreviewDataset(preview, augmentation=flip)[0]
    np.testing.assert_allclose(displayed["coords"][:, 0], [(0., 6.), (0.125, 5.9375)])
    np.testing.assert_allclose(displayed["heatmaps"], flipped["heatmaps"])
    reference = displayed["candidate_reference"]
    np.testing.assert_allclose(reference["xy"], points)
    assert reference["source_scale"].item() == reference["source_scale_y"].item() == 0.5


def test_meiji_holdout_scores_estimates_only_in_diagnostics(meiji_3cam_root: Path) -> None:
    from src.tasks.ball_detection.data.selection import (
        DatasetSpec,
        Selection,
        TrainingInputs,
    )
    from src.tasks.ball_detection.evaluation.holdout_inference import FramePredictions
    from src.tasks.ball_detection.evaluation.holdout_metrics import (
        clip_references,
        summarize_holdout,
    )

    root = meiji_3cam_root
    clip = BallDataset(root, "meiji").clips[0]
    path = root / clip.annotation
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    rows[3]["point"] = dict(rows[0]["point"], kind="occlusion_estimated",
                            reported_visibility="occluded", occluded=True)
    rows[3]["normalized_xy"] = rows[0]["normalized_xy"]
    _rewrite_jsonl(root, path, rows)
    spec = DatasetSpec(name="meiji", root=root.name)
    inputs = TrainingInputs(Selection(datasets=[spec], teacher="observed_only", source_weights=None),
                            root.parent.joinpath)
    refs = clip_references(inputs, clip.clip_id)
    predictions = FramePredictions(
        refs.uv.copy(), np.asarray([1, 0, 1, 0], np.float32),
        refs.uv[:, None], np.ones((4, 1), np.float32), np.ones((4, 1), bool),
        np.zeros(4, np.int64), np.arange(4, dtype=np.int64),
    )
    result = summarize_holdout(refs, predictions, score_threshold=0.5, distance_px=20, near_wrist_px=100)
    assert result["overall_observed"]["reference_frames"] == 2
    assert result["overall_observed"]["recall"] == 1
    assert result["visibility/not_occluded"]["reference_frames"] == 3
    assert result["visibility/unlocated_or_unreviewed"]["frames"] == 0
    for name in ("point_kind/interpolated", "point_kind/occlusion_estimated", "visibility/occluded"):
        assert result[name]["reference_frames"] == 1
        assert result[name]["recall"] == 0
