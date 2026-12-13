"""Real synthetic review -> sealed adoption -> immutable store, on CPU only."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.tasks.ball_detection.annotation.review.contracts import (
    BallEdits,
    BallObservation,
    Note,
)
from src.tasks.ball_detection.data.datasets.contracts import SPLITS
from src.tasks.ball_detection.data.datasets.observations import annotation_states
from src.tasks.ball_detection.data.datasets.reader import CameraClip
from src.tasks.ball_detection.data.teacher import Entry, Policy, teacher
from src.tasks.ball_detection.dataset_statistics.counts import review_frame
from src.tasks.ball_detection.generate_dataset.publishing.contracts import (
    BallPublicationPolicy,
    PublishRequest,
    SourceSplit,
)
from src.tasks.ball_detection.generate_dataset.publishing.publisher import (
    BallPublisher,
    published_web,
)
from src.tasks.ball_detection.visualization.io.store_frames import StoreSceneFrames
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    PublicationReceipt,
    content_digest,
)
from tests.support.tasks.ball_detection.annotation import Environment


def seal(env: Environment, *, sealed: bool = True) -> ArtifactRef:
    image = env.page((*range(8), 31))
    visible = BallObservation(
        track_id="ball", state="visible", center=(16.0, 12.0), origin="manual"
    )
    env.apply(
        BallEdits(
            operations=(
                env.replace(0, image, observations=(visible,)),
                env.replace(31, image, presence="absent"),
                env.replace(
                    1,
                    image,
                    observations=(visible,),
                    boundaries=("hit",),
                    notes=(
                        Note(
                            note_id="reviewed", text="visible after hit", blocking=False
                        ),
                    ),
                ),
                env.replace(2, image, presence="absent", boundaries=("hit", "bounce")),
                env.replace(3, image, presence="unknown"),
                env.replace(
                    4,
                    image,
                    observations=(visible,),
                    notes=(
                        Note(
                            note_id="blur",
                            text="uncertain exact location",
                            blocking=True,
                        ),
                    ),
                ),
                env.replace(
                    5,
                    image,
                    observations=(
                        BallObservation(
                            track_id="ball",
                            state="occluded",
                            center=None,
                            origin="manual",
                        ),
                    ),
                ),
                env.replace(
                    6,
                    image,
                    observations=(
                        BallObservation(
                            track_id="ball",
                            state="occluded",
                            center=(16.0, 12.0),
                            origin="manual",
                        ),
                    ),
                ),
                env.replace(
                    7,
                    image,
                    observations=(
                        visible,
                        BallObservation(
                            track_id="other",
                            state="visible",
                            center=(32.0, 12.0),
                            origin="manual",
                        ),
                    ),
                ),
            ),
            images=(image,),
        )
    )
    adopted: ArtifactRef = env.adapter.prepare_adoption(
        env.layout,
        env.context,
        env.manifest,
        env.head(),
        (env.telemetry((image,)),),
        reason="synthetic publication test",
    )
    if sealed:
        env.store.seal(env.head(), adopted, env.adapter)
    return adopted


def _assert_reviewed_teachers(clip: CameraClip) -> None:
    entries: tuple[Entry, ...] = ("convnext", "temporal")
    policies: tuple[Policy, ...] = (
        "observed_only", "observed_and_interpolated", "located"
    )
    # Keep the four published rows identical apart from their split assignment.
    for split in SPLITS:
        rows = [replace(clip[i], split=split) for i in range(1, 5)]
        for entry, policy in product(entries, policies):
            labels = [
                teacher(row, entry=entry, policy=policy, endpoints=False, pseudo_labels=None)
                for row in rows
            ]
            assert [label.heatmap for label in labels] == [
                "positive", "negative", "masked", "masked"
            ], (split, entry, policy)
            assert [label.observed_xy for label in labels] == [
                (16.0, 12.0), None, None, None
            ]
            assert labels[1].absence == "reviewed_empty"
            for label in labels[2:]:
                assert label.points == () and label.absence is None
                assert label.heatmap_weight == label.position_weight == 0


def test_jpeg_only_review_and_publication_share_exact_image_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import os

    from hydra import compose, initialize_config_dir

    from src.tasks.ball_detection.visualization.preview.dataset import PreviewDataset
    from src.utils.paths import PROJECT_ROOT

    policy = BallPublicationPolicy(
        jpeg_quality=90,
        source_splits=(
            SourceSplit(source_id=content_digest(["local", "fixture"]), split="train"),
        ),
    )
    env = Environment(tmp_path / "annotation", jpeg=True, publication_policy=policy)
    assert not list(env.layout.root.rglob("*.mp4"))
    # Both fresh renderer pages and cached images work after video deletion.
    first = env.page((0, 1, 2))
    assert env.page((0, 1, 2)) == first
    request = PublishRequest(
        plan=env.plan_ref, product="frames", adoptions=(seal(env),)
    )

    def no_encode(*args, **kwargs):
        raise AssertionError("publication must not JPEG-encode saved frames again")

    monkeypatch.setattr("cv2.imencode", no_encode)
    receipt_ref = BallPublisher(env.layout).publish(request)
    receipt = read_document(env.layout, receipt_ref, PublicationReceipt)
    store = published_web(env.layout, receipt.snapshot)
    clip = store.read_clip(store.clips[0].clip_id)
    assert len(store.clips) == 1
    assert clip[1].event == "hit"
    assert clip[2].event == "unlabeled" and clip[2].absence_reason == "absent"
    assert clip[3].absence_reason is None and clip[3].reviewed
    assert clip[3].presence == "unknown"
    assert clip[4].notes == "uncertain exact location"
    _assert_reviewed_teachers(clip)
    scene = StoreSceneFrames(store, clip)
    assert scene.annotated(3) and scene.annotated(4)
    assert scene.supervised(1) and scene.supervised(2)
    assert not scene.supervised(3) and not scene.supervised(4)
    assert scene.labels(4)[0].state == "observed"
    assert (scene.labels(4)[0].x, scene.labels(4)[0].y) == (16.0, 12.0)
    assert [review_frame(clip, i)["supervision"] for i in (1, 2, 3, 4)] == [
        "scored_positive",
        "scored_negative",
        "reference",
        "reference",
    ]
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"), version_base="1.3"
    ):
        config = compose(
            "preview_heatmaps",
            overrides=[
                f"paths.data_root={store.root.parents[1]}", "model.num_frames=4",
                "data.image_size=[32,64]", "data.heatmap_size=[32,64]",
            ],
        )
    windows = PreviewDataset(config)
    assert not clip[0].is_target and not clip[31].is_target
    assert clip[0].review_notes == clip[31].review_notes == ()
    context = windows[0]
    assert context["supervised"][0] and context["candidate_reference"]["observed"][0]
    assert context["candidate_reference"]["xy"][0].tolist() == [16.0, 12.0]
    negative = windows[len(windows) - 1]
    assert negative["supervised"][-1] and not negative["visibility"][-1].any()
    preview = windows[1]
    assert preview["supervised"].tolist() == [True, True, False, False]
    assert preview["candidate_reference"]["observed"].tolist() == [True, False, False, False]
    facts = annotation_states(clip)
    assert facts.unknown[1:5].tolist() == [False, False, True, False]
    assert facts.review_excluded[1:5].tolist() == [False, False, True, True]
    assert (
        facts.visible_observation[4] and facts.evidence[4] and not facts.supervision[4]
    )
    assert clip[4].review_notes == (
        Note(note_id="blur", text="uncertain exact location", blocking=True),
    )
    assert clip[5].balls[0].kind == "unresolved" and clip[5].balls[0].occluded
    assert [b.xy_native for b in clip[7].balls] == [(16.0, 12.0), (32.0, 12.0)]
    assert env.manifest.jpeg is not None
    source_path = env.layout.artifact_path(env.manifest.media)
    published_path = store.root / store.clips[0].shard
    assert os.path.samefile(source_path, published_path)
    assert published_path.stat().st_nlink == 2
    for row, jpeg in zip(clip, env.manifest.jpeg.frames, strict=True):
        assert hashlib.sha256(row.image.read_jpeg()).hexdigest() == jpeg.digest
    assert BallPublisher(env.layout).publish(request) == receipt_ref


@pytest.mark.parametrize("sealed,split", [(False, True), (True, False)])
def test_no_dataset_without_seal_and_split(
    tmp_path: Path, sealed: bool, split: bool
) -> None:
    policy = BallPublicationPolicy(
        source_splits=(
            SourceSplit(source_id=content_digest(["local", "fixture"]), split="train"),
        )
        if split
        else ()
    )
    env = Environment(tmp_path / "annotation", publication_policy=policy)
    request = PublishRequest(
        plan=env.plan_ref, product="frames", adoptions=(seal(env, sealed=sealed),)
    )
    with pytest.raises(ValueError, match="sealed" if not sealed else "split"):
        BallPublisher(env.layout).publish(request)
    assert not (tmp_path / "data/ball_detection/web").exists()


def test_concurrent_publication_encodes_video_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2

    policy = BallPublicationPolicy(
        source_splits=(
            SourceSplit(source_id=content_digest(["local", "fixture"]), split="train"),
        )
    )
    env = Environment(tmp_path / "annotation", publication_policy=policy)
    request = PublishRequest(
        plan=env.plan_ref, product="frames", adoptions=(seal(env),)
    )
    encode = Mock(wraps=cv2.imencode)
    monkeypatch.setattr(cv2, "imencode", encode)
    publisher = BallPublisher(env.layout)
    with ThreadPoolExecutor(max_workers=2) as pool:
        references = list(pool.map(publisher.publish, [request, request]))
    assert references[0] == references[1]
    assert encode.call_count == len(env.manifest.frames)
    store = published_web(
        env.layout,
        read_document(env.layout, references[0], PublicationReceipt).snapshot,
    )
    store.verify()
    assert len(store.clips) == 1
    # The original MP4 is intact. Only the separately encoded output changed.
    shard = store.root / store.clips[0].shard
    payload = bytearray(shard.read_bytes())
    payload[len(payload) // 2] ^= 1
    shard.write_bytes(payload)
    with pytest.raises(ValueError, match="SHA-256"):
        publisher.publish(request)
