from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.tasks.base.generate_dataset import (
    CourtKeypointArtifactMetadata,
    CourtKeypointContract,
    build_court_view_record,
    inject_court_keypoint_artifact_metadata,
    inject_scene_court_keypoint_metadata,
    resolve_court_keypoint_contract,
)
from src.tasks.base.model_io import write_model_artifact_court_keypoint_contract
from src.tasks.blcs.generate_dataset.io.dataset_io import BLCS_DATASET_SCHEMA_ID
from src.tasks.blcs.visualization.inference.service import (
    InferenceService,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.schema.court_normalization import court_coordinate_normalization_metadata
from tests.support.physics.ball_record import simulated_record

SINGLE_FORMS = ("single_object",)


REFERENCE_SINGLE_FORMS = ("single_object_camera_view_v2",)


MULTI_FORMS = ("multi_object", "multi_object_broadcast")


def _trajectory_config(
    *,
    name: str,
    selector: str,
    scene_dir: str = "blcs/single_object",
    input_profile: str = "multiview",
    num_court_tokens: int = 14,
    max_seq_len: int = 256,
    max_num_cameras: int = 4,
    seq_len_range: Sequence[int] = (128, 128),
    num_views_range: Sequence[int] = (3, 4),
) -> dict[str, Any]:
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tasks/blcs/configs"), version_base="1.3"
    ):
        config = compose(config_name="train")
    model = dict(OmegaConf.to_container(config.model, resolve=True))
    model.update(
        name=name,
        io={"input_profile": input_profile},
        num_court_tokens=num_court_tokens,
        max_seq_len=max_seq_len,
    )
    if input_profile == "multiview":
        model["max_num_cameras"] = max_num_cameras
    return {
        "model": model,
        "court_keypoints": {"selector": selector},
        "data": {
            "scene_dir": scene_dir,
            "seq_len_range": list(seq_len_range),
            "num_views_range": list(num_views_range),
        },
    }


def _write_checkpoint(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "hyper_parameters": {"config": config},
        "court_coordinate_normalization": court_coordinate_normalization_metadata(),
    }
    write_model_artifact_court_keypoint_contract(
        checkpoint,
        resolve_court_keypoint_contract(config["court_keypoints"]["selector"]),
    )
    torch.save(checkpoint, path)


def _write_form(
    data_root: Path,
    form: str,
    *,
    scene_ids: Sequence[str],
    num_cameras: int,
    num_balls: int,
    frames: int,
    split_files: bool = True,
    present: bool = False,
) -> Path:
    contract = resolve_court_keypoint_contract(
        "camera_view_v2" if form.endswith("_camera_view_v2") else "physical_v1"
    )
    form_dir = data_root / "blcs" / form
    (form_dir / "scenes").mkdir(parents=True)
    artifact = CourtKeypointArtifactMetadata.from_contract(
        contract,
        dataset_schema_id=BLCS_DATASET_SCHEMA_ID,
    )
    (form_dir / "meta.json").write_text(
        json.dumps(
            inject_court_keypoint_artifact_metadata(
                {},
                artifact,
                location=str(form_dir),
            )
        ),
        encoding="utf-8",
    )
    for scene_id in scene_ids:
        _write_scene(
            form_dir,
            scene_id,
            contract=contract,
            artifact=artifact,
            num_cameras=num_cameras,
            num_balls=num_balls,
            frames=frames,
            present=present,
        )
    if split_files:
        (form_dir / "test.txt").write_text(
            "\n".join(scene_ids[:2]) + "\n",
            encoding="utf-8",
        )
        (form_dir / "split_info.json").write_text(
            json.dumps({"n_scenes": {"train": 0, "val": 0, "test": len(scene_ids)}}),
            encoding="utf-8",
        )
    return form_dir


def _write_scene(
    form_dir: Path,
    scene_id: str,
    *,
    contract: CourtKeypointContract,
    artifact: CourtKeypointArtifactMetadata,
    num_cameras: int,
    num_balls: int,
    frames: int,
    present: bool,
    fps: float = 30.0,
) -> None:
    scene_dir = form_dir / "scenes" / scene_id
    scene_dir.mkdir()
    records = [
        build_court_view_record(
            camera_id=f"cam_{index}",
            camera_center_court_m=(float(index), 16.0, 3.0),
            contract=contract,
        )
        for index in range(num_cameras)
    ]
    meta: dict[str, Any] = {
        "scene_id": scene_id,
        "rally_length": 1,
        "end_reason": "out",
        "winner_side": None,
        "shots": [],
        "fps_out": fps,
        "sim_fps": 240,
        "num_frames": frames,
        "num_cameras_sampled": num_cameras,
        "num_cameras": num_cameras,
        "court_coordinate_normalization": court_coordinate_normalization_metadata(),
        "physics_config": {},
        "court_config": {"net_post_offset_x": 0.914},
        "track_instances": [],
    }
    meta = inject_scene_court_keypoint_metadata(
        meta,
        artifact,
        records,
        location=str(scene_dir),
    )
    (scene_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    slots = 10 if num_balls > 1 else 1
    world: np.ndarray = np.arange(frames * slots * 3, dtype=np.float32).reshape(
        frames, slots, 3
    )
    np.save(scene_dir / "ball_pos_world.npy", world)
    np.save(scene_dir / "ball_pos_norm.npy", world / 11.885)
    np.save(scene_dir / "ball_vel_world.npy", np.zeros_like(world))
    np.save(scene_dir / "ball_vel_norm.npy", np.zeros_like(world))
    _, physics = simulated_record(frames, output_fps=int(fps), sim_fps=240)
    for key, value in physics.to_arrays().items():
        np.save(scene_dir / f"{key}.npy", value)
    if present:
        presence: np.ndarray = np.zeros((frames, slots), dtype=bool)
        presence[:, 0] = True
        presence[:-1, 1] = True
        np.save(scene_dir / "ball_present.npy", presence)
    for index in range(num_cameras):
        prefix = f"cam_{index}_"
        np.save(
            scene_dir / f"{prefix}ball_uv.npy",
            np.full((frames, slots, 2), 0.5, dtype=np.float32),
        )
        np.save(
            scene_dir / f"{prefix}ball_vis.npy",
            np.ones((frames, slots), dtype=bool),
        )
        np.save(
            scene_dir / f"{prefix}ball_visibility_ratio.npy",
            np.array(0.75, dtype=np.float32),
        )
        np.save(
            scene_dir / f"{prefix}court_kp_uv.npy",
            np.full((20, 2), 0.4, dtype=np.float32),
        )
        np.save(
            scene_dir / f"{prefix}court_kp_vis.npy",
            np.ones((20,), dtype=bool),
        )
        np.save(
            scene_dir / f"{prefix}court_visibility_count.npy",
            np.array(20.0, dtype=np.float32),
        )
    scalars: dict[str, Any] = {"num_cameras": num_cameras, "num_balls": num_balls}
    for index, record in enumerate(records):
        scalars[f"cam_{index}_params"] = {
            "C": list(record.camera_center_court_m),
            "R": np.eye(3).tolist(),
            "f": 1108.5,
            "cx": 640.0,
            "cy": 360.0,
            "w": 1280,
            "h": 720,
        }
    (scene_dir / "scalars.json").write_text(json.dumps(scalars), encoding="utf-8")


def _build_dataset(tmp_path: Path) -> None:
    _write_form(
        tmp_path / "data",
        "single_object",
        scene_ids=["scene_000000", "scene_000001"],
        num_cameras=6,
        num_balls=1,
        frames=6,
    )
    _write_form(
        tmp_path / "data",
        "single_object_broadcast",
        scene_ids=["scene_000000", "scene_000001"],
        num_cameras=2,
        num_balls=1,
        frames=6,
    )
    _write_form(
        tmp_path / "data",
        "single_object_camera_view_v2",
        scene_ids=["scene_000000", "scene_000001"],
        num_cameras=4,
        num_balls=1,
        frames=6,
    )
    for form in MULTI_FORMS:
        _write_form(
            tmp_path / "data",
            form,
            scene_ids=["scene_000000", "scene_000001"],
            num_cameras=6 if form == "multi_object" else 2,
            num_balls=2,
            frames=6,
            present=True,
        )
    _write_form(
        tmp_path / "data",
        "multi_object_camera_view_v2",
        scene_ids=["scene_000000", "scene_000001"],
        num_cameras=6,
        num_balls=2,
        frames=6,
        present=True,
    )


def _service(tmp_path: Path, **kwargs: Any) -> InferenceService:
    return InferenceService(
        tmp_path / "outputs",
        tmp_path / "ckpt",
        tmp_path / "data",
        **kwargs,
    )


def _single_checkpoint(tmp_path: Path) -> str:
    _write_checkpoint(
        tmp_path / "ckpt" / "blcs" / "single.ckpt",
        _trajectory_config(
            name="blcs_multiview_axial",
            selector="physical_v1",
            scene_dir="blcs/single_object",
            input_profile="multiview",
            max_seq_len=8,
            seq_len_range=(4, 4),
            num_views_range=(1, 1),
        ),
    )
    return "checkpoints:blcs/single.ckpt"
