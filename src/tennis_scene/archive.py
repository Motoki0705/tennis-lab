"""NPZ archive I/O for :class:`src.tennis_scene.schema.SceneResult`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import DTypeLike, NDArray

from src.tasks.base.generate_dataset import extract_court_keypoint_contract_metadata
from src.tasks.base.model_io.court_keypoint_contract import (
    validate_neural_court_observation_order,
)
from src.tennis_scene.ball_event_schema import BALL_EVENT_FIELDS
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_FIELDS
from src.tennis_scene.schema import (
    SCENE_MASK_FIELDS,
    SCENE_REASON_FIELDS,
    SceneResult,
    require_scene_schema_version,
    validate_scene_result_arrays,
)

_VERSIONED_ARRAYS = (
    *SCENE_MASK_FIELDS, *SCENE_REASON_FIELDS, *BALL_EVENT_FIELDS, *PLAYER_IDENTITY_FIELDS,
)


def _validate_observation_order(metadata: dict[str, Any]) -> None:
    contract = extract_court_keypoint_contract_metadata(
        metadata, location="Scene archive"
    )
    if contract is not None:
        validate_neural_court_observation_order(metadata, contract.contract)
    for key in ("reference", "court_reference"):
        context = metadata.get(key)
        if context is not None:
            nested = extract_court_keypoint_contract_metadata(
                context, location=f"Scene archive {key}"
            )
            if nested is not None:
                validate_neural_court_observation_order(context, nested.contract)


def _metadata_sidecar_path(path: Path) -> Path:
    return path.with_suffix(".metadata.json")


def _optional_array(
    archive: np.lib.npyio.NpzFile,
    name: str,
    *,
    dtype: DTypeLike = None,
) -> NDArray[Any] | None:
    if name not in archive.files:
        return None
    return np.asarray(archive[name], dtype=dtype)


def save_scene_result(result: SceneResult, path: str | Path) -> None:
    """Save a scene result to an uncompressed NPZ plus its mandatory JSON sidecar.

    Body vertices are nearly all of a scene. Deflate makes them only 9% smaller,
    and every reader and check would then wait for it.
    """
    validate_scene_result_arrays(result)
    archive_path = Path(path)
    if archive_path.suffix != ".npz":
        raise ValueError(f"Scene archive path must use the .npz suffix: {archive_path}")
    if not isinstance(result.metadata, dict):
        raise TypeError("Scene metadata must be a dictionary")
    _validate_observation_order(result.metadata)
    metadata_text = json.dumps(
        result.metadata,
        ensure_ascii=False,
        indent=2,
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, Any] = {
        "num_frames": result.num_frames,
        "fps": result.fps,
        "width": result.width,
        "height": result.height,
        "court_kp": result.court_kp,
        "court_vis": result.court_vis,
        "player_position": result.player_position,
        "player_yaw": result.player_yaw,
    }
    optional_arrays = {
        "smpl_body_pose": result.smpl_body_pose,
        "smpl_global_orient": result.smpl_global_orient,
        "smpl_betas": result.smpl_betas,
        "player_canonical_pose": result.player_canonical_pose,
        "smpl_vertices_local": result.smpl_vertices_local,
        "gvhmr_aligned_player_position": result.gvhmr_aligned_player_position,
        "gvhmr_aligned_player_yaw": result.gvhmr_aligned_player_yaw,
        "gvhmr_aligned_smpl_global_orient": (result.gvhmr_aligned_smpl_global_orient),
        "gvhmr_aligned_smpl_vertices_local": (result.gvhmr_aligned_smpl_vertices_local),
        "ball_uv": result.ball_uv,
        "ball_vis": result.ball_vis,
        "ball_3d": result.ball_3d,
        "human_kp_2d": result.human_kp_2d,
        "human_kp_vis": result.human_kp_vis,
        "player_track_ids": result.player_track_ids,
        "player_kp_3d": result.player_kp_3d,
    }
    arrays.update(
        (name, value) for name, value in optional_arrays.items() if value is not None
    )
    arrays.update({
        name: getattr(result, name)
        for name in _VERSIONED_ARRAYS
        if getattr(result, name) is not None
    })

    np.savez(archive_path, **arrays)
    with _metadata_sidecar_path(archive_path).open("w", encoding="utf-8") as handle:
        handle.write(metadata_text)


def load_scene_result(path: str | Path) -> SceneResult:
    """Load a scene and validate its stored event and identity columns."""
    archive_path = Path(path)
    if archive_path.is_dir() or archive_path.name == "scene.json":
        from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
        archive_path = indexed_scene_path(archive_path / "scene.json" if archive_path.is_dir() else archive_path)
    sidecar_path = _metadata_sidecar_path(archive_path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Scene metadata sidecar not found: {sidecar_path}")
    with sidecar_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise TypeError(f"Scene metadata must be a JSON object: {sidecar_path}")

    _validate_observation_order(metadata)
    version = require_scene_schema_version(metadata)
    with np.load(archive_path, allow_pickle=False) as archive:
        if version == 5 and len(set(archive.files)) != len(archive.files):
            raise ValueError("SceneResult v5 archive has duplicate array names")
        for name in (*SCENE_MASK_FIELDS, *SCENE_REASON_FIELDS):
            expected = np.bool_ if name in SCENE_MASK_FIELDS else np.uint8
            if name not in archive.files or archive[name].dtype != expected:
                raise ValueError(f"v2 archive requires {name} with dtype {expected}")
        extension: dict[str, Any] = {
            name: _optional_array(archive, name)
            for name in _VERSIONED_ARRAYS
        }
        result = SceneResult(
            num_frames=int(archive["num_frames"]),
            fps=float(archive["fps"]),
            width=int(archive["width"]),
            height=int(archive["height"]),
            court_kp=np.asarray(archive["court_kp"], dtype=np.float32),
            court_vis=np.asarray(archive["court_vis"], dtype=np.float32),
            player_position=np.asarray(archive["player_position"], dtype=np.float32),
            player_yaw=np.asarray(archive["player_yaw"], dtype=np.float32),
            smpl_body_pose=_optional_array(archive, "smpl_body_pose", dtype=np.float32),
            smpl_global_orient=_optional_array(
                archive, "smpl_global_orient", dtype=np.float32
            ),
            smpl_betas=_optional_array(archive, "smpl_betas", dtype=np.float32),
            smpl_vertices_local=_optional_array(
                archive, "smpl_vertices_local", dtype=np.float32
            ),
            gvhmr_aligned_player_position=_optional_array(
                archive, "gvhmr_aligned_player_position", dtype=np.float32
            ),
            gvhmr_aligned_player_yaw=_optional_array(
                archive, "gvhmr_aligned_player_yaw", dtype=np.float32
            ),
            gvhmr_aligned_smpl_global_orient=_optional_array(
                archive, "gvhmr_aligned_smpl_global_orient", dtype=np.float32
            ),
            gvhmr_aligned_smpl_vertices_local=_optional_array(
                archive, "gvhmr_aligned_smpl_vertices_local", dtype=np.float32
            ),
            ball_uv=_optional_array(archive, "ball_uv", dtype=np.float32),
            ball_vis=_optional_array(archive, "ball_vis", dtype=np.bool_),
            ball_3d=_optional_array(archive, "ball_3d", dtype=np.float32),
            human_kp_2d=_optional_array(archive, "human_kp_2d", dtype=np.float32),
            human_kp_vis=_optional_array(archive, "human_kp_vis", dtype=np.float32),
            player_track_ids=_optional_array(
                archive, "player_track_ids", dtype=None if version == 5 else np.int32
            ),
            player_kp_3d=_optional_array(archive, "player_kp_3d", dtype=np.float32),
            **extension,
            player_canonical_pose=_optional_array(
                archive, "player_canonical_pose", dtype=np.float32
            ),
            metadata=metadata,
        )
    validate_scene_result_arrays(result)
    return result
