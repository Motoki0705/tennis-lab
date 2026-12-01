"""SceneResult v5 cross-clip identity columns and metadata."""

from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import pairwise
from typing import TYPE_CHECKING, Any, TypedDict, cast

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


class PlayerIdentityInterval(TypedDict):
    start_frame: int
    end_frame: int
    global_player_id: str


class PlayerIdentityRow(TypedDict):
    local_player_index: int
    player_track_id: int
    status: str
    global_player_id: str | None
    purity: str
    frame_intervals: list[PlayerIdentityInterval]
    reason: str


def _nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _array(
    result: SceneResult, name: str, dtype: DTypeLike, shape: tuple[int, ...]
) -> NDArray[Any]:
    value = getattr(result, name)
    if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
        raise ValueError(f"SceneResult v5 {name} must be {np.dtype(dtype)} with shape {shape}")
    return value


def validate_identity_registry_fields(
    document: Mapping[str, Any], *, location: str,
) -> list[str]:
    """Validate the registry reference common to scenes and video sidecars."""
    if not _nonempty_text(document.get("identity_scope")):
        raise ValueError(f"{location}.identity_scope must be a non-empty string")
    if type(document.get("registry_version")) is not int or document["registry_version"] < 1:
        raise ValueError(f"{location}.registry_version must be a positive integer")
    registry_ids = document.get("registry_ids")
    if (
        not isinstance(registry_ids, list)
        or not registry_ids
        or not all(_nonempty_text(gid) for gid in registry_ids)
        or len(set(registry_ids)) != len(registry_ids)
    ):
        raise ValueError(f"{location}.registry_ids must contain unique non-empty IDs")
    return registry_ids


def validate_identity_link_fields(document: Mapping[str, Any], *, location: str) -> None:
    """Validate the identity method metadata shared by scenes and links."""
    if not _nonempty_text(document.get("method")):
        raise ValueError(f"{location}.method must be a non-empty string")
    if document.get("source") not in PLAYER_IDENTITY_SOURCES:
        raise ValueError(f"Unknown {location}.source")
    if document.get("margin_kind") not in PLAYER_IDENTITY_MARGIN_KINDS:
        raise ValueError(f"Unknown {location}.margin_kind")
    if document.get("statuses") != list(PLAYER_IDENTITY_STATUSES):
        raise ValueError(f"Invalid {location}.statuses order")


def validate_identity_digest(value: object, *, location: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{location} must be a SHA-256 digest")


def _validate_mixed_intervals(
    intervals: list[object], registry_ids: set[str], frames: int | None, location: str,
) -> None:
    bounds: list[tuple[int, int]] = []
    identities: set[str] = set()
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
            or not 0 <= start < stop
            or (frames is not None and stop > frames)
            or not isinstance(gid, str)
            or gid not in registry_ids
        ):
            raise ValueError(f"{location}.frame_intervals has an invalid interval or ID")
        bounds.append((start, stop))
        identities.add(gid)
    if any(stop > next_start for (_, stop), (next_start, _) in pairwise(sorted(bounds))):
        raise ValueError(f"{location}.frame_intervals overlap")
    if len(identities) < 2:
        raise ValueError(f"{location}.frame_intervals must identify at least two players")


def validate_player_identity_rows(
    rows: object, registry_ids: list[str], *, location: str, frames: int | None = None,
) -> list[PlayerIdentityRow]:
    """Validate one clip's P-axis rows from scene metadata or the video sidecar."""
    if not isinstance(rows, list):
        raise ValueError(f"{location} must be a list of player rows")
    registry = set(registry_ids)
    track_ids: set[int] = set()
    accepted: set[str] = set()
    for p, entry in enumerate(rows):
        row_location = f"{location}[{p}]"
        if (
            not isinstance(entry, dict)
            or type(entry.get("local_player_index")) is not int
            or entry["local_player_index"] != p
            or type(entry.get("player_track_id")) is not int
            or not -(2**31) <= entry["player_track_id"] < 2**31
        ):
            raise ValueError(f"{row_location} must match the P axis and player_track_ids")
        if "local_player_id" in entry:
            raise ValueError(f"{row_location} uses local_player_index and player_track_id")
        track_id = entry["player_track_id"]
        if track_id in track_ids:
            raise ValueError(f"{row_location} has a duplicate player_track_id")
        track_ids.add(track_id)
        status = entry.get("status")
        if status not in PLAYER_IDENTITY_STATUSES or not _nonempty_text(entry.get("reason")):
            raise ValueError(f"{row_location} requires a valid status and non-empty reason")
        intervals, purity = entry.get("frame_intervals"), entry.get("purity")
        if not isinstance(intervals, list) or "global_player_id" not in entry:
            raise ValueError(f"{row_location} requires frame_intervals and global_player_id")
        if status != "mixed_track" and intervals:
            raise ValueError(f"{row_location}.frame_intervals is reserved for mixed_track")
        gid = entry["global_player_id"]
        if status == "accepted":
            if not isinstance(gid, str) or gid not in registry or purity != "pure":
                raise ValueError(f"{row_location} accepted ID must be registered with pure purity")
            if gid in accepted:
                raise ValueError(f"{row_location} has a duplicate accepted global player ID")
            accepted.add(gid)
        elif gid is not None:
            raise ValueError(f"{row_location} {status} requires no global ID")
        elif status == "mixed_track":
            if purity != "mixed":
                raise ValueError(f"{row_location} mixed_track requires mixed purity")
            _validate_mixed_intervals(intervals, registry, frames, row_location)
        elif purity not in ("pure", "unknown"):
            raise ValueError(f"{row_location} {status} requires pure or unknown purity")
    return cast(list[PlayerIdentityRow], rows)


def validate_scene_player_identities(result: SceneResult, *, version: int) -> None:
    """Enforce identity metadata and P-axis agreement independently of ball events."""
    if version < 5:
        if "player_identities" in result.metadata or any(
            getattr(result, name) is not None for name in PLAYER_IDENTITY_FIELDS
        ):
            raise ValueError("Player identity metadata and columns require SceneResult v5")
        return
    if version != 5:
        raise ValueError(f"Unsupported SceneResult version for player identities: {version}")

    players, frames = result.player_position.shape[0], result.num_frames
    track_ids = _array(result, "player_track_ids", np.int32, (players,))
    if len(np.unique(track_ids)) != players:
        raise ValueError("SceneResult v5 player_track_ids must be unique within a clip")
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
    if type(metadata.get("version")) is not int or metadata["version"] != 1:
        raise ValueError("player_identities.version must be 1")
    registry_ids = validate_identity_registry_fields(metadata, location="player_identities")
    validate_identity_link_fields(metadata, location="player_identities")
    validate_identity_digest(
        metadata.get("links_manifest_sha256"), location="player_identities.links_manifest_sha256",
    )
    if metadata["margin_kind"] == "none" and np.any(margins != 0):
        raise ValueError("Player identity margins must be zero for margin_kind='none'")

    registry = {gid: index for index, gid in enumerate(registry_ids)}
    for name, values in (
        ("player_global_id_index", indices),
        ("player_frame_global_id_index", frame_indices),
    ):
        if np.any((values < -1) | (values >= len(registry))):
            raise ValueError(f"{name} contains an index outside the registry")

    per_player = validate_player_identity_rows(
        metadata.get("per_player"), registry_ids, location="player_identities.per_player", frames=frames,
    )
    if len(per_player) != players:
        raise ValueError("player_identities.per_player must contain one row per P-axis entry")
    for p, entry in enumerate(per_player):
        location = f"player_identities.per_player[{p}]"
        status = PLAYER_IDENTITY_STATUSES[statuses[p]]
        if entry["player_track_id"] != track_ids[p]:
            raise ValueError(f"{location} must match the P axis and player_track_ids")
        if entry["status"] != status:
            raise ValueError(f"{location} requires a matching status")

        index = int(indices[p])
        if status == "accepted":
            if index < 0 or entry["global_player_id"] != registry_ids[index]:
                raise ValueError(f"{location} accepted ID and index must agree")
            if np.any(frame_indices[p] != index):
                raise ValueError(f"{location} accepted frame indices must match its index")
            continue
        if index != -1 or margins[p] != 0:
            raise ValueError(f"{location} {status} requires no global ID and zero margin")
        if status == "mixed_track":
            expected: NDArray[np.int32] = np.full(frames, -1, dtype=np.int32)
            for interval in entry["frame_intervals"]:
                expected[interval["start_frame"]:interval["end_frame"]] = registry[interval["global_player_id"]]
            if not np.array_equal(frame_indices[p], expected):
                raise ValueError(f"{location} frame indices disagree with frame_intervals")
        else:
            if np.any(frame_indices[p] != -1):
                raise ValueError(f"{location} {status} requires unassigned frames")
            if status == "unresolved" and metadata["source"] == "annotation" and scores[p] != 0:
                raise ValueError(f"{location} unresolved annotation requires zero score")
