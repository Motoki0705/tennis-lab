"""Deterministic SLCS dataset fixtures: canonical clip export plus a published SceneResult v2."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tasks.slcs.data.annotation import SLCSDataIndex
from src.tasks.slcs.data.dino_tokens import (
    DinoTokenSpec,
    sample_frame_indices,
    write_dino_tokens,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.human_annotation.export import (
    CameraExportPlan,
    ClipExportPlan,
    ExportSettings,
    export_clip,
)
from src.tennis_scene.human_annotation.project import ClipSource, HumanAnnotationProject
from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.schema import SceneResult
from src.utils.video import probe_video_info, save_video_rgb
from tests.support.tennis_scene.annotations import publish_dataset_annotations

FIXTURE_DINO_CHECKPOINT_BYTES = b"SLCS fake encoder checkpoint for CPU fixtures\n"
FIXTURE_DINO_CHECKPOINT_SHA256 = hashlib.sha256(FIXTURE_DINO_CHECKPOINT_BYTES).hexdigest()

DEFAULT_FIXTURE_DINO_SPEC = DinoTokenSpec(
    backbone="dinov3_vitb16",
    patch_size=16,
    image_height=48,
    image_width=64,
    embed_dim=8,
    frame_stride=10,
)


@dataclass(frozen=True, slots=True)
class SLCSFixtureDatasetConfig:
    """Shape and seed parameters for the test-only dataset composer."""

    videos: tuple[str, ...] = ("match_001", "match_002", "match_003")
    clips_per_video: int = 1
    num_frames: int = 37
    num_players: int = 2
    # Two views so that the v2 ball teacher (triangulated, >=2 views) exists.
    num_cameras: int = 2
    num_court_kp: int = 14
    width: int = 64
    height: int = 48
    fps: float = 30.0
    seed: int = 7
    ball_visibility: float = 0.85
    dino_spec: DinoTokenSpec = field(default_factory=lambda: DEFAULT_FIXTURE_DINO_SPEC)


def make_fixture_scene(
    config: SLCSFixtureDatasetConfig,
    rng: np.random.Generator,
    camera_ids: tuple[str, ...],
) -> SceneResult:
    """Create one deterministic random SceneResult v2 obeying the SLCS data contract.

    Every player root/heading is valid; ball 3D is valid exactly where at
    least two views see the ball, as the v2 contract requires. Joints and SMPL
    are not reconstructed (zero with invalid masks).
    """
    num_frames = config.num_frames
    num_players = config.num_players
    num_cameras = config.num_cameras
    yaw = rng.uniform(-np.pi, np.pi, size=(num_players, num_frames)).astype(np.float32)
    position = rng.uniform(-0.5, 0.5, size=(num_players, num_frames, 3)).astype(
        np.float32
    )
    for player in range(num_players):
        position[player, :, 1] += -5.0 if player % 2 == 0 else 5.0
    position[..., 2] = 0.0
    ball = rng.uniform(-1.0, 1.0, size=(num_frames, 3)).astype(np.float32)
    ball[:, 2] = np.abs(ball[:, 2]) + 0.2
    ball_vis = rng.random((num_cameras, num_frames)) < config.ball_visibility
    ball_valid = ball_vis.sum(axis=0) >= 2
    ball[~ball_valid] = 0.0
    players_valid: NDArray[np.bool_] = np.ones((num_players, num_frames), dtype=bool)
    no_joints: NDArray[np.bool_] = np.zeros((num_players, num_frames, 17), dtype=bool)
    return SceneResult(
        num_frames=num_frames,
        fps=config.fps,
        width=config.width,
        height=config.height,
        court_kp=rng.uniform(
            0, 1, size=(num_cameras, num_frames, config.num_court_kp, 2)
        ).astype(np.float32),
        court_vis=np.ones(
            (num_cameras, num_frames, config.num_court_kp), dtype=np.float32
        ),
        player_position=position,
        player_yaw=yaw,
        smpl_body_pose=np.zeros((num_players, num_frames, 63), dtype=np.float32),
        smpl_global_orient=np.zeros((num_players, num_frames, 3), dtype=np.float32),
        smpl_betas=np.zeros((num_players, 10), dtype=np.float32),
        ball_uv=rng.uniform(0, 1, size=(num_cameras, num_frames, 2)).astype(np.float32),
        ball_vis=ball_vis,
        ball_3d=ball,
        human_kp_2d=rng.uniform(
            0, 1, size=(num_players, num_cameras, num_frames, 17, 2)
        ).astype(np.float32),
        human_kp_vis=rng.uniform(
            0.4, 1.0, size=(num_players, num_cameras, num_frames, 17)
        ).astype(np.float32),
        player_track_ids=np.arange(num_players, dtype=np.int32),
        player_kp_3d=np.zeros((num_players, num_frames, 17, 3), dtype=np.float32),
        player_observed=players_valid.copy(),
        player_valid=players_valid.copy(),
        player_heading_valid=players_valid.copy(),
        player_kp_3d_vis=no_joints,
        player_smpl_valid=np.zeros((num_players, num_frames), dtype=bool),
        ball_3d_valid=ball_valid,
        player_rejection_code=np.zeros((num_players, num_frames), dtype=np.uint8),
        player_kp_3d_rejection_code=np.ones((num_players, num_frames, 17), dtype=np.uint8),
        ball_rejection_code=(~ball_valid).astype(np.uint8),
        metadata={
            "scene_schema_version": 2,
            "pipeline_contract": "declared_components_v1",
            "status": "ok",
            "validity_statistics": {"fixture": True},
            "court_reference": {"camera_ids": list(camera_ids)},
        },
    )


def _export_clip_fixture(
    layout: MatchLayout,
    sources: list[ClipSource],
    *,
    clip_index: int,
    config: SLCSFixtureDatasetConfig,
) -> ClipManifest:
    start = clip_index * config.num_frames
    end = start + config.num_frames
    cameras = tuple(
        CameraExportPlan(
            source.camera_id, source.path, 0.0, probe_video_info(source.path), tuple(range(start, end))
        )
        for source in sources
    )
    plan = ClipExportPlan(
        layout=layout,
        clip_name=f"clip_{clip_index:03d}",
        global_start_sec=start / config.fps,
        global_end_sec=end / config.fps,
        fps=config.fps,
        width=config.width,
        height=config.height,
        num_frames=config.num_frames,
        cameras=cameras,
    )
    result = export_clip(
        plan,
        ExportSettings(
            output_dir=layout.root,
            fps=config.fps,
            width=config.width,
            height=config.height,
            crf=10,
            overwrite=False,
        ),
    )
    return ClipManifest.load(result.clip_dir)


def build_slcs_dataset_fixture(
    dataset_root: str | Path,
    config: SLCSFixtureDatasetConfig | None = None,
) -> SLCSDataIndex:
    """Compose a complete fixture through canonical manifest/annotation writers."""
    cfg = config or SLCSFixtureDatasetConfig()
    root = Path(dataset_root).resolve()
    rng = np.random.default_rng(cfg.seed)
    manifests: list[ClipManifest] = []
    for match_id in cfg.videos:
        layout = MatchLayout(root / match_id)
        layout.raw_dir.mkdir(parents=True)
        sources = [ClipSource(layout.raw_video(f"cam{i}"), f"cam{i}") for i in range(cfg.num_cameras)]
        for source in sources:
            frames = rng.integers(
                0, 255, size=(cfg.num_frames * cfg.clips_per_video, cfg.height, cfg.width, 3),
                dtype=np.uint8,
            )
            save_video_rgb(frames, source.path, fps=cfg.fps, crf=10)
        save_annotation(layout, HumanAnnotationProject(match_id=match_id, sources=sources))
        scenes: dict[str, SceneResult] = {}
        for clip_index in range(cfg.clips_per_video):
            manifest = _export_clip_fixture(layout, sources, clip_index=clip_index, config=cfg)
            manifests.append(manifest)
            scenes[manifest.clip_id] = make_fixture_scene(cfg, rng, manifest.camera_ids)
        publish_dataset_annotations(layout.root, scenes)

    for manifest in manifests:
        frame_idx = sample_frame_indices(cfg.num_frames, cfg.dino_spec.frame_stride)
        tokens_by_camera = {
            camera_id: (
                rng.normal(
                    size=(
                        len(frame_idx),
                        cfg.dino_spec.num_tokens,
                        cfg.dino_spec.embed_dim,
                    )
                ).astype(np.float16),
                frame_idx,
            )
            for camera_id in manifest.camera_ids
        }
        write_dino_tokens(
            manifest,
            tokens_by_camera,
            cfg.dino_spec,
            generator={
                "fixture": "tests.support.tasks.slcs.dataset",
                "checkpoint_sha256": FIXTURE_DINO_CHECKPOINT_SHA256,
            },
        )
    return SLCSDataIndex.load(root)


__all__ = [
    "DEFAULT_FIXTURE_DINO_SPEC",
    "FIXTURE_DINO_CHECKPOINT_BYTES",
    "FIXTURE_DINO_CHECKPOINT_SHA256",
    "SLCSFixtureDatasetConfig",
    "build_slcs_dataset_fixture",
    "make_fixture_scene",
]
