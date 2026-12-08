"""Make a real update from serialized SceneResult labels and a v3 checkpoint."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.ball_refiner_3d.configuration.model import ModelConfig
from src.tasks.ball_refiner_3d.events import EVENT_CLASSES
from src.tasks.ball_refiner_3d.model_io.checkpoint import CHECKPOINT_SCHEMA
from src.tasks.ball_refiner_3d.models.generators.regression import RegressionRefiner
from src.tasks.ball_refiner_3d.post_training.dataset import (
    PREPARED_SCHEMA,
    PreparedDataset,
    prepare_clip,
    save_clip,
    sha256_file,
)
from src.tasks.ball_refiner_3d.post_training.labels import Annotations, Event
from src.tasks.ball_refiner_3d.post_training.motion import BodySkeleton
from src.tasks.ball_refiner_3d.scripts.post_train import main
from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.ball_event_schema import ball_event_metadata
from src.tennis_scene.human_annotation.timeline import source_frame_index
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.schema import SceneResult
from src.utils.io import write_json_atomic
from tests.support.tennis_scene.video_dataset import add_clip

pytestmark = pytest.mark.integration


def _archive(path: Path) -> SceneResult:
    frames = 12
    frame_valid: NDArray[np.bool_] = np.ones(frames, dtype=np.bool_)
    root = np.tile(np.array([[[1, -4, 1]]], np.float32), (1, frames, 1))
    positions = np.tile(np.array([[1, -3, 2]], np.float32), (frames, 1))
    positions[4] = 0
    frame_valid[4] = False
    joints_valid: NDArray[np.bool_] = np.zeros((1, frames, 17), dtype=np.bool_)
    scene = SceneResult(
        frames,
        60000 / 1001,
        640,
        360,
        np.zeros((2, frames, 14, 2), np.float32),
        np.ones((2, frames, 14), np.float32),
        root,
        np.zeros((1, frames), np.float32),
        ball_uv=np.zeros((2, frames, 2), np.float32),
        ball_vis=np.repeat(frame_valid[None], 2, axis=0),
        ball_3d=positions,
        ball_3d_valid=frame_valid,
        ball_rejection_code=(~frame_valid).astype(np.uint8),
        player_track_ids=np.array([5], np.int32),
        human_kp_2d=np.zeros((1, 2, frames, 17, 2), np.float32),
        human_kp_vis=np.ones((1, 2, frames, 17), np.float32),
        player_kp_3d=np.zeros((1, frames, 17, 3), np.float32),
        player_kp_3d_vis=joints_valid,
        player_kp_3d_rejection_code=(~joints_valid).astype(np.uint8),
        player_observed=np.ones((1, frames), dtype=np.bool_),
        player_valid=np.ones((1, frames), dtype=np.bool_),
        player_rejection_code=np.zeros((1, frames), dtype=np.uint8),
        player_heading_valid=np.zeros((1, frames), dtype=np.bool_),
        player_smpl_valid=np.zeros((1, frames), dtype=np.bool_),
        metadata={
            "scene_schema_version": 3,
            "player_sides": [-1],
            "court_reference": {},
            "ball_events": ball_event_metadata(
                "annotation",
                {
                    "code_commit": "a" * 40,
                    "annotation_sha256": "b" * 64,
                    "labeler": "fixture",
                    "labeler_original": "Fixture",
                },
            ),
        },
        ball_event_frame=np.array([2, 5, 8], np.int32),
        ball_event_kind=np.array([0, 1, 2], np.uint8),
        ball_event_status=np.array([0, 1, 0], np.uint8),
        ball_event_coverage=np.ones(frames, dtype=np.bool_),
        ball_event_in_point=np.array([True, True, False]),
        ball_event_frame_uncertainty=np.array([8, 5, 3], np.uint8),
        ball_event_subtype=np.array([0, 7, 4], np.uint8),
        ball_event_side=np.array([-1, 0, 0], np.int8),
    )
    save_scene_result(scene, path)
    return load_scene_result(path)


def test_motion_runner_uses_worktree_links_and_scores_two_label_sources(
    tmp_path: Path,
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    worktree_link = tmp_path / "worktree-shared"
    worktree_link.symlink_to(shared, target_is_directory=True)
    prepared = shared / "prepared"
    scene = _archive(tmp_path / "scene.npz")
    skeleton = BodySkeleton(
        np.zeros((22, 3), np.float32), np.arange(22, dtype=np.int32) - 1
    )
    reference = Annotations(
        (Event(6, "bounce", "certain", True, None),),
        np.ones(scene.num_frames, dtype=np.bool_),
    )
    clips = {}
    for role in ("train", "val", "test"):
        clip = prepare_clip(
            scene, role, skeleton, Annotations.from_scene(scene), reference if role == "test" else None
        )
        clips[role] = save_clip(prepared / "clips" / f"{role}.npz", clip)
    manifest_sha256 = "f" * 64
    write_json_atomic(
        prepared / "inputs.json",
        {
            "manifest_sha256": manifest_sha256,
            "schema": PREPARED_SCHEMA,
            "splits": {role: [role] for role in clips},
            "clips": clips,
        },
    )
    config = ModelConfig(
        3, "regression", 16, 1, 2, 0.05, 2, 32, 8, 10000, "swiglu", False
    )
    checkpoint = shared / "ball.pt"
    torch.save(
        {
            "schema": CHECKPOINT_SCHEMA,
            "fps": 60,
            "event_classes": list(EVENT_CLASSES),
            "event_sigma_frames": 2.0,
            "model_config": asdict(config),
            "model": RegressionRefiner(config).state_dict(),
        },
        checkpoint,
    )
    output = shared / "fit"
    command = [
        "run",
        "--dataset",
        str(worktree_link / prepared.name),
        "--manifest-sha256",
        manifest_sha256,
        "--prepared-sha256",
        sha256_file(prepared / "inputs.json"),
        "--checkpoint",
        str(worktree_link / checkpoint.name),
        "--checkpoint-sha256",
        sha256_file(checkpoint),
        "--output",
        str(worktree_link / output.name),
        "--mode",
        "set-attention",
        "--seed",
        "42",
        "--epochs",
        "1",
        "--device",
        "cpu",
    ]
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_threads = torch.get_num_threads()
    try:
        main(command)
    finally:
        torch.use_deterministic_algorithms(previous_determinism)
        torch.set_num_threads(previous_threads)
    run = json.loads((output / "run.json").read_text())
    assert run["state"] == "complete" and run["best_epoch"] == 1
    weights = torch.load(output / "best.pt", weights_only=True)
    assert weights["fusion"]["interaction.output.weight"].count_nonzero() > 0
    assert weights["identity"]["checkpoint_sha256"] == sha256_file(checkpoint)
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["annotation"]["all"]["by_class"]["net"]["events"] == 1
    assert metrics["annotation"]["in_point"]["by_class"]["net"]["events"] == 0
    assert metrics["independent"]["all"]["by_class"]["bounce"]["events"] == 1
    with np.load(output / "predictions" / "test.npz") as prediction:
        assert prediction["manifest_sha256"].item() == manifest_sha256
        assert prediction["fps"].item() == scene.fps
        np.testing.assert_array_equal(prediction["frame"], np.arange(scene.num_frames))
        assert not prediction["ball_valid"][4]
        assert prediction["event_logits"].shape == (scene.num_frames, 3)


@pytest.mark.parametrize("problem", (None, "shared-source-frame", "reference-in-val"))
def test_prepare_reads_match_labels_and_the_adopted_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str | None,
) -> None:
    import src.tasks.ball_refiner_3d.post_training.dataset as dataset

    layout = MatchLayout(tmp_path / "match_001")
    test_names = [f"clip_{index:03d}" for index in range(90, 97)]
    splits = {"train": ["clip_000"], "val": ["clip_001"], "test": test_names}
    reference_names = set(test_names[1:])
    if problem == "reference-in-val":
        reference_names.remove(test_names[-1])
        reference_names.add("clip_001")
    monkeypatch.setattr(dataset, "SPLIT_COUNTS", {role: len(names) for role, names in splits.items()})
    skeleton = BodySkeleton(np.zeros((22, 3), np.float32), np.arange(22, dtype=np.int32) - 1)
    monkeypatch.setattr(BodySkeleton, "load", staticmethod(lambda _path: skeleton))
    smplx = tmp_path / "neutral.npz"
    smplx.write_bytes(b"fixture neutral model")
    template = _archive(tmp_path / "scene.npz")
    write_json_atomic(layout.evaluation_splits_json, {
        "schema_version": 1, "match_id": layout.match_id, "splits": splits,
    })

    for index, name in enumerate(clip for names in splits.values() for clip in names):
        clip_id = layout.clip_id(name)
        scene = replace(template, metadata={**template.metadata, "dataset_clip_id": clip_id})
        add_clip(
            layout.root, clip_id, frames=scene.num_frames, fps=scene.fps,
            width=scene.width, height=scene.height, cameras=2,
        )
        clip_json = layout.clip_json(name)
        clip = json.loads(clip_json.read_bytes())
        start = float(index)
        stop = start + scene.num_frames / scene.fps
        if problem == "shared-source-frame" and index < 2:
            boundary = (scene.num_frames - 0.4) / scene.fps
            start, stop = (0.0, boundary) if index == 0 else (boundary, boundary + scene.num_frames / scene.fps)
        clip.update(global_start_sec=start, global_end_sec=stop)
        for camera in clip["cameras"]:
            offset = 0.7 / scene.fps if camera["camera_id"] == "cam0" else 0.0
            camera.update(
                offset_sec=offset,
                source_frame_start=source_frame_index(
                    start, offset_sec=offset, fps=scene.fps, frame_count=1000,
                ),
                source_frame_end=source_frame_index(
                    start + (scene.num_frames - 1) / scene.fps,
                    offset_sec=offset, fps=scene.fps, frame_count=1000,
                ),
            )
        if problem == "shared-source-frame" and index < 2:
            edge = "source_frame_end" if index == 0 else "source_frame_start"
            assert clip["cameras"][0][edge] == 12
            assert clip["cameras"][1][edge] == (11 if index == 0 else 12)
        write_json_atomic(clip_json, clip)
        media = {
            camera: sha256_file(layout.clip_video(name, camera))
            for camera in clip["camera_ids"]
        }
        videos = [
            {"camera_id": camera, "path": layout.relative(layout.clip_video(name, camera)),
             "sha256": digest, "fps": scene.fps, "num_frames": scene.num_frames,
             "width": scene.width, "height": scene.height}
            for camera, digest in media.items()
        ]
        root = layout.clip_scene_dir(name)
        store = ClipStore(root, {"clip_id": clip_id, "videos": videos})
        artifact = store.publish(
            "scene_assembly", scene, ArtifactCodec(SceneResult),
            schema="scene_result", version=scene.schema_version, identity={"task": "assembly"},
            dependencies={}, provenance={},
        )
        archive = export_scene(store, scene, artifact, node="scene_assembly")
        config = root / "configs" / "pipeline.yaml"
        config.parent.mkdir()
        config.write_text("device: cpu\n")
        write_json_atomic(root / "annotation.json", {
            "clip_id": clip_id, "clip_manifest_sha256": sha256_file(clip_json),
            "media_sha256": media, "scene_index": "scene.json",
            "scene_result": archive.relative_to(root).as_posix(),
            "pipeline_config": config.relative_to(root).as_posix(),
        })
        write_json_atomic(layout.ball_events_json(name), {
            "schema_version": 1, "clip_id": clip_id, "created_by": "fixture",
            "fps": scene.fps, "num_frames": scene.num_frames, "media_sha256": media,
            "player_hint_camera": None,
            "events": [
                {"id": "bounce", "kind": "bounce", "subtype": "bounce", "frame": 7,
                 "frame_uncertainty": 0, "status": "certain", "cameras": ["cam1"],
                 "evidence": "First bounce."},
            ],
            "unlabelable": [{"start": 8, "end": 9, "reason": "Hidden."}],
            "excluded_events": [],
            "point_outcome": {"created_by": "fixture", "terminal_cause": "unknown", "serve_attempts": []},
        })
        if name in reference_names:
            write_json_atomic(layout.evaluation_dir / "independent_ball_events" / f"{name}.json", {
                "schema": "tennis_scene.independent_ball_event_labels.v1",
                "source": "ai", "role": "scoring", "clip_id": clip_id,
                "fps": scene.fps, "frames": scene.num_frames, "media_sha256": media,
                "events": [{"frame": 6, "kind": "bounce", "status": "certain"}],
                "unlabelable": [],
            })

    manifest_sha = generate_match_manifest(layout.root)["manifest_sha256"]
    checksums_sha = sha256_file(layout.checksums)
    output = tmp_path / "prepared"
    args = [
        "prepare", "--match-directory", str(layout.root), "--manifest-sha256", manifest_sha,
        "--smplx", str(smplx), "--output", str(output), "--checksums-sha256",
    ]
    with pytest.raises(ValueError, match="pinned input"):
        main([*args, "0" * 64])
    assert not output.exists()

    errors = {
        "shared-source-frame": "Source frames overlap across splits.*raw/cam0.mp4",
        "reference-in-val": "six independent scoring labels.*test split",
    }
    if problem is not None:
        with pytest.raises(ValueError, match=errors[problem]):
            main([*args, checksums_sha])
        assert not output.exists()
        return

    threads = torch.get_num_threads()
    try:
        main([*args, checksums_sha])
    finally:
        torch.set_num_threads(threads)
    prepared = PreparedDataset.load(output, sha256_file(output / "inputs.json"), manifest_sha)
    assert prepared.inputs["match_checksums_sha256"] == checksums_sha
    assert prepared.inputs["splits"] == {
        role: [layout.clip_id(name) for name in names] for role, names in splits.items()
    }
    test_clips = prepared.split("test")
    assert {
        clip.clip_id for clip in test_clips if clip.reference is not None
    } == {layout.clip_id(name) for name in reference_names}
    test_clip = test_clips[-1]
    assert test_clip.labels.events == (Event(7, "bounce", "certain", True, "bounce"),)
    assert np.flatnonzero(~test_clip.labels.coverage).tolist() == [8, 9]
    assert test_clip.reference is not None
    assert test_clip.reference.events == (Event(6, "bounce", "certain", True, None),)
    np.testing.assert_array_equal(test_clip.motion.ball_m[2], [1, -3, 2])
    assert test_clip.motion.track_ids == (5, None, None, None)
