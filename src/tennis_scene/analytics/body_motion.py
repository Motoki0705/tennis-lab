"""Compact per-clip body and ball motion for 3D replay (``body_motion.v1``).

The record keeps what a viewer needs to pose a generic body on every
SceneResult frame: the court position of the body root, the pelvis rotation
and the 21 body joint rotations, with the mask of frames that have a placed
body, and the triangulated ball. Nothing is estimated again, smoothed or
interpolated. The bone lengths of each track are stored with it. The person's
body surface is not.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.utils.body_kinematics import load_body_kinematics
from src.utils.geometry.matrices import (
    SMPL_Y_UP_TO_COURT_Z_UP,
    axis_angle_to_rotation_matrix,
    rotation_matrix_z,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.identity.benchmark import IdentityClip

BODY_MOTION_TABLE: Final = "clip_body_motions"
BODY_MOTION_VERSION: Final[Literal["body_motion.v1"]] = "body_motion.v1"
BODY_JOINTS: Final = 22
ROOT_STEPS_PER_M: Final = 1000
# A tracked ball can lie further from the court than the 32 m that millimetres reach.
BALL_STEPS_PER_M: Final = 500
ROTATION_STEPS_PER_RAD: Final = 4096
_BODY_CHANNELS = 3 + 3 * BODY_JOINTS
_BALL_CHANNELS = 3
_OFFSET_DECIMALS = 4
_SCENE_FIELDS = (
    "player_track_ids", "player_position", "player_yaw", "player_smpl_valid",
    "smpl_global_orient", "smpl_body_pose", "smpl_betas", "ball_3d", "ball_3d_valid",
)


def _quantize(values: NDArray[np.floating], steps: int, valid: NDArray[np.bool_], name: str) -> NDArray[np.int16]:
    scaled = np.where(valid[..., None], np.asarray(values, np.float64), 0.0) * steps
    if not np.isfinite(scaled).all() or np.abs(scaled).max(initial=0.0) > np.iinfo(np.int16).max:
        raise ValueError(f"Body motion {name} is not finite or outside the stored range")
    return np.asarray(np.rint(scaled), np.int16)


def _encode_channels(values: NDArray[np.int16]) -> bytes:
    """Frame differences of ``(T, C)`` values, zigzag coded, channel by channel, low bytes before high bytes."""
    # Differences wrap at 16 bits, so every int16 series is restored exactly.
    delta = np.diff(values.astype(np.int64), axis=0, prepend=0).astype(np.int16).T.astype(np.int32)
    zigzag = ((delta << 1) ^ (delta >> 31)).astype(np.uint16)
    planes = np.stack([zigzag & 0xFF, zigzag >> 8]).astype(np.uint8)
    return bytes(planes.tobytes())


def _decode_channels(block: bytes, frames: int, channels: int) -> NDArray[np.int16]:
    size = frames * channels
    low, high = np.frombuffer(block, np.uint8, size), np.frombuffer(block, np.uint8, size, size)
    zigzag = (low.astype(np.int32) | high.astype(np.int32) << 8).reshape(channels, frames)
    delta = (zigzag >> 1) ^ -(zigzag & 1)
    return np.cumsum(delta, axis=1).astype(np.int16).T


@dataclass(frozen=True)
class BodyMotion:
    """Quantized bodies ``(P, T, ...)`` and ball ``(T, 3)`` on consecutive frames; masked values are zero."""

    root: NDArray[np.int16]  # (P, T, 3) millimetres in SceneResult court coordinates
    rotations: NDArray[np.int16]  # (P, T, 22, 3) rotation vectors, 1/4096 rad
    valid: NDArray[np.bool_]  # (P, T)
    ball: NDArray[np.int16]  # (T, 3) in 1/500 m
    ball_valid: NDArray[np.bool_]  # (T,)

    def __post_init__(self) -> None:
        players, frames = self.valid.shape
        shapes = {
            "root": (self.root, (players, frames, 3), np.int16),
            "rotations": (self.rotations, (players, frames, BODY_JOINTS, 3), np.int16),
            "valid": (self.valid, (players, frames), np.bool_),
            "ball": (self.ball, (frames, 3), np.int16),
            "ball_valid": (self.ball_valid, (frames,), np.bool_),
        }
        for name, (value, shape, dtype) in shapes.items():
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Body motion {name} must have shape {shape} and dtype {np.dtype(dtype)}")

    @property
    def players(self) -> int:
        return int(self.valid.shape[0])

    @property
    def frames(self) -> int:
        return int(self.valid.shape[1])

    def window(self, slot: int, start: int, stop: int) -> BodyMotion:
        """One slot and the ball on the half-open frame range, which must lie inside the clip."""
        if not (0 <= slot < self.players and 0 <= start < stop <= self.frames):
            raise ValueError("Body motion window is outside the clip")
        return BodyMotion(
            self.root[slot : slot + 1, start:stop], self.rotations[slot : slot + 1, start:stop],
            self.valid[slot : slot + 1, start:stop], self.ball[start:stop], self.ball_valid[start:stop],
        )

    def block(self) -> bytes:
        """Each slot's channels and mask in slot order, then the ball's."""
        parts = []
        for slot in range(self.players):
            channels = np.concatenate([self.root[slot], self.rotations[slot].reshape(self.frames, -1)], axis=1)
            parts += [_encode_channels(channels), self.valid[slot].astype(np.uint8).tobytes()]
        return b"".join([*parts, _encode_channels(self.ball), self.ball_valid.astype(np.uint8).tobytes()])

    @classmethod
    def from_block(cls, block: bytes, players: int, frames: int) -> BodyMotion:
        body, ball = frames * (2 * _BODY_CHANNELS + 1), frames * (2 * _BALL_CHANNELS + 1)
        if players < 1 or frames < 1 or len(block) != players * body + ball:
            raise ValueError("Body motion block length disagrees with its players and frames")

        def tracks(offset: int, channels: int) -> tuple[NDArray[np.int16], NDArray[np.bool_]]:
            coded = 2 * channels * frames
            mask = np.frombuffer(block, np.uint8, frames, offset + coded)
            if mask.max() > 1:
                raise ValueError("Body motion mask must be 0 or 1")
            return _decode_channels(block[offset : offset + coded], frames, channels), mask.astype(np.bool_)

        bodies = [tracks(slot * body, _BODY_CHANNELS) for slot in range(players)]
        channels = np.stack([values for values, _ in bodies])
        ball_values, ball_valid = tracks(players * body, _BALL_CHANNELS)
        return cls(
            channels[..., :3], channels[..., 3:].reshape(players, frames, BODY_JOINTS, 3),
            np.stack([valid for _, valid in bodies]), ball_values, ball_valid,
        )


def compress_blocks(motions: Sequence[BodyMotion]) -> bytes:
    """One zlib stream of the motions' blocks, in order."""
    return zlib.compress(b"".join(motion.block() for motion in motions), 9)


@dataclass(frozen=True)
class RestSkeleton:
    """Rest joints of the neutral body model and how they move with the shape coefficients."""

    joints: NDArray[np.float64]  # (22, 3)
    shape_directions: NDArray[np.float64]  # (22, 3, 10)
    parents: tuple[int, ...]

    @classmethod
    def read(cls, model_path: Path) -> RestSkeleton:
        assets = load_body_kinematics(model_path)
        return cls(
            np.asarray(assets["smplx_rest_joints"], np.float64),
            np.asarray(assets["smplx_joint_shapedirs"], np.float64),
            tuple(int(parent) for parent in assets["smplx_parents"]),
        )

    def offsets(self, betas: NDArray[np.floating], scale: float) -> list[list[float]]:
        """Scaled parent-relative joint offsets in metres; the root's own offset is zero."""
        joints = (self.joints + self.shape_directions @ np.asarray(betas, np.float64)) * scale
        offsets = np.zeros_like(joints)
        offsets[1:] = joints[1:] - joints[list(self.parents[1:])]
        rounded: list[list[float]] = np.round(offsets, _OFFSET_DECIMALS).tolist()
        return rounded


@dataclass(frozen=True)
class ClipMotion:
    motion: BodyMotion
    # Slot, track_id, scale and joint_offsets_m. The last two are null for a track that was never placed.
    tracks: list[dict[str, Any]]

    @property
    def sha256(self) -> str:
        """Hash of the uncompressed block: the compressor's version must not change it."""
        return sha256(self.motion.block()).hexdigest()


def _placement_scale(metadata: Mapping[str, Any], track: int, placed: bool) -> float | None:
    scale = metadata["body_placement"]["players"][str(track)]["scale"]
    if scale is None and not placed:
        return None
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not isfinite(scale) or scale <= 0:
        raise ValueError(f"Player track {track} requires a recorded positive body scale")
    return float(scale)


def clip_body_motion(
    arrays: Mapping[str, Any], metadata: Mapping[str, Any], skeleton: RestSkeleton
) -> ClipMotion:
    """Quantize the placed bodies of a SceneResult v5 archive."""
    tracks = np.asarray(arrays["player_track_ids"])
    valid = np.asarray(arrays["player_smpl_valid"])
    if valid.dtype != np.bool_ or valid.ndim != 2:
        raise ValueError("Body motion requires the SceneResult body mask")
    players, frames = valid.shape
    shapes = {
        "player_track_ids": (players,), "player_position": (players, frames, 3), "player_yaw": (players, frames),
        "smpl_global_orient": (players, frames, 3), "smpl_body_pose": (players, frames, 3 * (BODY_JOINTS - 1)),
        "smpl_betas": (players, 10), "ball_3d": (frames, 3), "ball_3d_valid": (frames,),
    }
    for name, shape in shapes.items():
        if np.asarray(arrays[name]).shape != shape:
            raise ValueError(f"Body motion requires {name} with shape {shape}")
    if len(set(tracks.tolist())) != players:
        raise ValueError("Body motion requires unique player track IDs")
    # SceneResult encodes the pelvis rotation as a compensation that the renderer undoes the same way.
    pelvis = (
        rotation_matrix_z(np.asarray(arrays["player_yaw"]))
        @ SMPL_Y_UP_TO_COURT_Z_UP
        @ axis_angle_to_rotation_matrix(np.asarray(arrays["smpl_global_orient"])).swapaxes(-1, -2)
    )
    pelvis[~valid] = np.eye(3)
    pelvis_vectors = Rotation.from_matrix(pelvis.reshape(-1, 3, 3)).as_rotvec().reshape(players, frames, 3)
    rotations = np.concatenate([pelvis_vectors, np.asarray(arrays["smpl_body_pose"])], axis=-1)
    ball_valid = np.asarray(arrays["ball_3d_valid"])
    motion = BodyMotion(
        root=_quantize(arrays["player_position"], ROOT_STEPS_PER_M, valid, "root position"),
        rotations=_quantize(rotations, ROTATION_STEPS_PER_RAD, valid, "rotation").reshape(
            players, frames, BODY_JOINTS, 3
        ),
        valid=valid,
        ball=_quantize(arrays["ball_3d"], BALL_STEPS_PER_M, ball_valid, "ball position"),
        ball_valid=ball_valid,
    )
    described = []
    for slot, track in enumerate(tracks.tolist()):
        scale = _placement_scale(metadata, track, bool(valid[slot].any()))
        offsets = None if scale is None else skeleton.offsets(np.asarray(arrays["smpl_betas"])[slot], scale)
        described.append({"slot": slot, "track_id": track, "scale": scale, "joint_offsets_m": offsets})
    return ClipMotion(motion, described)


def read_clip_body_motion(clip: IdentityClip, skeleton: RestSkeleton) -> ClipMotion:
    metadata = clip.metadata.read_json()
    with clip.open_archive() as archive:
        arrays = {name: archive[name] for name in _SCENE_FIELDS}
    return clip_body_motion(arrays, metadata, skeleton)
