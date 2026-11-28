"""SceneResult v5 cross-clip identity columns and metadata."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import DTypeLike, NDArray

if TYPE_CHECKING:
    from src.tennis_scene.schema import SceneResult

PLAYER_IDENTITY_SOURCES = ("annotation", "auto_link")
PLAYER_IDENTITY_STATUSES = ("accepted", "unresolved", "new_identity", "mixed_track")
PLAYER_IDENTITY_MARGIN_KINDS = ("none", "swap_margin", "row_margin")
PLAYER_IDENTITY_FIELDS = (
    "player_global_id_index",
    "player_identity_status",
    "player_identity_score",
    "player_identity_margin",
    "player_frame_global_id_index",
)


def _nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _array(
    result: SceneResult, name: str, dtype: DTypeLike, shape: tuple[int, ...]
) -> NDArray[Any]:
    value = getattr(result, name)
    if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
        raise ValueError(f"SceneResult v5 {name} must be {np.dtype(dtype)} with shape {shape}")
    return value


def _mixed_frame_indices(
    intervals: list[object], registry: dict[str, int], frames: int, location: str
) -> NDArray[np.int32]:
    expected: NDArray[np.int32] = np.full(frames, -1, dtype=np.int32)
    identities: set[int] = set()
    for interval in intervals:
        if not isinstance(interval, dict):
            raise ValueError(f"{location}.frame_intervals must contain objects")
        start, stop, gid = (
            interval.get("start_frame"),
            interval.get("end_frame"),
            interval.get("global_player_id"),
        )
        if (
            type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= frames
            or not isinstance(gid, str)
            or gid not in registry
        ):
            raise ValueError(f"{location}.frame_intervals has an invalid interval or ID")
        if np.any(expected[start:stop] != -1):
            raise ValueError(f"{location}.frame_intervals overlap")
        index = registry[gid]
        expected[start:stop] = index
        identities.add(index)
    if len(identities) < 2:
        raise ValueError(f"{location}.frame_intervals must identify at least two players")
    return expected


def validate_scene_player_identities(result: SceneResult, *, version: int) -> None:
    """Enforce identity metadata and array agreement without changing the P axis."""
    if version < 5:
        if any(getattr(result, name) is not None for name in PLAYER_IDENTITY_FIELDS):
            raise ValueError("Player identity columns require SceneResult v5")
        return
    if version != 5:
        raise ValueError(f"Unsupported SceneResult version for player identities: {version}")

    players, frames = result.player_position.shape[0], result.num_frames
    track_ids = _array(result, "player_track_ids", np.int32, (players,))
    indices = _array(result, "player_global_id_index", np.int32, (players,))
    statuses = _array(result, "player_identity_status", np.uint8, (players,))
    scores = _array(result, "player_identity_score", np.float32, (players,))
    margins = _array(result, "player_identity_margin", np.float32, (players,))
    frame_indices = _array(result, "player_frame_global_id_index", np.int32, (players, frames))
    if not np.isfinite(scores).all() or not np.isfinite(margins).all():
        raise ValueError("Player identity scores and margins must be finite")
    if np.any(statuses >= len(PLAYER_IDENTITY_STATUSES)):
        raise ValueError("Unknown player_identity_status code")

    metadata = result.metadata.get("player_identities")
    if not isinstance(metadata, dict):
        raise ValueError("SceneResult v5 requires metadata.player_identities")
    for key in ("identity_scope", "method"):
        if not _nonempty_text(metadata.get(key)):
            raise ValueError(f"player_identities.{key} must be a non-empty string")
    if type(metadata.get("version")) is not int or metadata["version"] != 1:
        raise ValueError("player_identities.version must be 1")
    if type(metadata.get("registry_version")) is not int or metadata["registry_version"] < 1:
        raise ValueError("player_identities.registry_version must be a positive integer")
    source, margin_kind = metadata.get("source"), metadata.get("margin_kind")
    if source not in PLAYER_IDENTITY_SOURCES:
        raise ValueError("Unknown player_identities.source")
    if margin_kind not in PLAYER_IDENTITY_MARGIN_KINDS:
        raise ValueError("Unknown player_identities.margin_kind")
    if margin_kind == "none" and np.any(margins != 0):
        raise ValueError("Player identity margins must be zero for margin_kind='none'")
    if metadata.get("statuses") != list(PLAYER_IDENTITY_STATUSES):
        raise ValueError("Invalid player_identities.statuses order")
    links_digest = metadata.get("links_manifest_sha256")
    if not isinstance(links_digest, str) or re.fullmatch(r"[0-9a-f]{64}", links_digest) is None:
        raise ValueError("player_identities.links_manifest_sha256 must be a SHA-256 digest")

    registry_ids = metadata.get("registry_ids")
    if (
        not isinstance(registry_ids, list)
        or not registry_ids
        or not all(_nonempty_text(gid) for gid in registry_ids)
        or len(set(registry_ids)) != len(registry_ids)
    ):
        raise ValueError("player_identities.registry_ids must contain unique non-empty IDs")
    registry = {gid: index for index, gid in enumerate(registry_ids)}
    for name, values in (
        ("player_global_id_index", indices),
        ("player_frame_global_id_index", frame_indices),
    ):
        if np.any((values < -1) | (values >= len(registry))):
            raise ValueError(f"{name} contains an index outside the registry")

    per_player = metadata.get("per_player")
    if not isinstance(per_player, list) or len(per_player) != players:
        raise ValueError("player_identities.per_player must contain one row per P-axis entry")
    accepted: set[int] = set()
    for p, entry in enumerate(per_player):
        location = f"player_identities.per_player[{p}]"
        status = PLAYER_IDENTITY_STATUSES[statuses[p]]
        if (
            not isinstance(entry, dict)
            or type(entry.get("local_player_index")) is not int
            or entry["local_player_index"] != p
            or type(entry.get("player_track_id")) is not int
            or entry["player_track_id"] != track_ids[p]
        ):
            raise ValueError(f"{location} must match the P axis and player_track_ids")
        if entry.get("status") != status or not _nonempty_text(entry.get("reason")):
            raise ValueError(f"{location} requires a matching status and non-empty reason")
        intervals, purity = entry.get("frame_intervals"), entry.get("purity")
        if not isinstance(intervals, list) or "global_player_id" not in entry:
            raise ValueError(f"{location} requires frame_intervals and global_player_id")
        if status != "mixed_track" and intervals:
            raise ValueError(f"{location}.frame_intervals is reserved for mixed_track")

        index = int(indices[p])
        gid = entry["global_player_id"]
        if status == "accepted":
            if index < 0 or gid != registry_ids[index] or purity != "pure":
                raise ValueError(f"{location} accepted ID, purity and index must agree")
            if index in accepted:
                raise ValueError(f"{location} has a duplicate accepted global player ID")
            accepted.add(index)
            if np.any(frame_indices[p] != index):
                raise ValueError(f"{location} accepted frame indices must match its index")
            continue
        if index != -1 or gid is not None or margins[p] != 0:
            raise ValueError(f"{location} {status} requires no global ID and zero margin")
        if status == "mixed_track":
            if purity != "mixed":
                raise ValueError(f"{location} mixed_track requires mixed purity")
            expected = _mixed_frame_indices(intervals, registry, frames, location)
            if not np.array_equal(frame_indices[p], expected):
                raise ValueError(f"{location} frame indices disagree with frame_intervals")
        else:
            if purity not in ("pure", "unknown") or np.any(frame_indices[p] != -1):
                raise ValueError(f"{location} {status} requires unassigned frames and non-mixed purity")
            if status == "unresolved" and source == "annotation" and scores[p] != 0:
                raise ValueError(f"{location} unresolved annotation requires zero score")
