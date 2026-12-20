"""Stable camera identity and reference-view selection for camera geometry.

Canonical string camera IDs remain the semantic source of truth.  Integer
ranks are collision-free positions in a complete, lexicographically ordered
scene table; they are never hashes, parsed suffixes, or ranks within a
selected subset.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import torch

from src.tasks.base.generate_dataset.court_view import (
    CAMERA_VIEW_V2_SELECTOR,
    CourtKeypointContractError,
    CourtReferenceFrameProvenance,
    CourtViewRecord,
    build_reference_frame_provenance,
    validate_reference_frame_provenance,
)

STABLE_CAMERA_ID_TABLE_SCHEMA_VERSION: Final = 1


class ReferenceViewDataError(ValueError):
    """Raised when a stable-ID or reference-view contract is violated."""


class StableCameraIdTableError(ReferenceViewDataError):
    """Raised when the complete-scene camera ID table is invalid."""


class ReferenceViewSelectionError(ReferenceViewDataError):
    """Raised when one selection does not identify exactly one valid reference."""


def _validate_camera_ids(
    camera_ids: Sequence[str],
    *,
    location: str,
) -> tuple[str, ...]:
    ids = tuple(camera_ids)
    if not ids:
        raise StableCameraIdTableError(f"{location} must not be empty.")
    if any(type(camera_id) is not str or not camera_id.strip() for camera_id in ids):
        raise StableCameraIdTableError(
            f"{location} must contain non-empty canonical strings; got {ids!r}."
        )
    if len(set(ids)) != len(ids):
        raise StableCameraIdTableError(
            f"{location} must contain unique canonical strings; got {ids!r}."
        )
    return ids


@dataclass(frozen=True, slots=True)
class StableCameraIdTable:
    """Collision-free int64 codec built from every camera ID in one scene."""

    camera_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        ids = _validate_camera_ids(
            self.camera_ids,
            location="StableCameraIdTable.camera_ids",
        )
        expected = tuple(sorted(ids))
        if ids != expected:
            raise StableCameraIdTableError(
                "StableCameraIdTable.camera_ids must be in canonical "
                f"lexicographic order; expected {expected!r}, got {ids!r}."
            )
        if len(ids) - 1 > torch.iinfo(torch.int64).max:
            raise StableCameraIdTableError("Camera ID ranks do not fit in int64.")
        object.__setattr__(self, "camera_ids", ids)

    @classmethod
    def from_complete_scene_camera_ids(
        cls,
        camera_ids: Sequence[str],
    ) -> StableCameraIdTable:
        """Build the deterministic table from the complete scene ID domain."""
        ids = _validate_camera_ids(
            camera_ids,
            location="complete scene camera IDs",
        )
        return cls(camera_ids=tuple(sorted(ids)))

    @classmethod
    def from_mapping(
        cls,
        value: object,
        *,
        location: str = "stable_camera_id_table",
    ) -> StableCameraIdTable:
        """Parse an exact persisted table without deriving IDs from payloads."""
        if not isinstance(value, Mapping):
            raise StableCameraIdTableError(f"{location} must be a mapping.")
        mapping = cast("Mapping[object, object]", value)
        expected_fields = {"schema_version", "camera_ids"}
        if set(mapping) != expected_fields:
            raise StableCameraIdTableError(
                f"{location} must have exactly fields {sorted(expected_fields)!r}; "
                f"got {sorted(str(key) for key in mapping)!r}."
            )
        if (
            type(mapping["schema_version"]) is not int
            or mapping["schema_version"] != STABLE_CAMERA_ID_TABLE_SCHEMA_VERSION
        ):
            raise StableCameraIdTableError(
                f"{location}.schema_version must be "
                f"{STABLE_CAMERA_ID_TABLE_SCHEMA_VERSION}."
            )
        raw_ids = mapping["camera_ids"]
        if not isinstance(raw_ids, Sequence) or isinstance(
            raw_ids, (str, bytes, bytearray)
        ):
            raise StableCameraIdTableError(f"{location}.camera_ids must be a list.")
        if any(type(camera_id) is not str for camera_id in raw_ids):
            raise StableCameraIdTableError(
                f"{location}.camera_ids must contain only strings."
            )
        return cls(camera_ids=tuple(cast("Sequence[str]", raw_ids)))

    def to_dict(self) -> dict[str, object]:
        """Return the exact JSON-serializable table contract."""
        return {
            "schema_version": STABLE_CAMERA_ID_TABLE_SCHEMA_VERSION,
            "camera_ids": list(self.camera_ids),
        }

    def encode(self, camera_id: str) -> int:
        """Return one collision-free scene-table rank."""
        if type(camera_id) is not str or not camera_id.strip():
            raise StableCameraIdTableError(
                f"camera_id must be a non-empty canonical string, got {camera_id!r}."
            )
        try:
            return self.camera_ids.index(camera_id)
        except ValueError as error:
            raise StableCameraIdTableError(
                f"Camera ID {camera_id!r} is absent from the complete scene table "
                f"{self.camera_ids!r}."
            ) from error

    def encode_many(self, camera_ids: Sequence[str]) -> tuple[int, ...]:
        """Encode selected IDs against this complete table, never the subset."""
        return tuple(self.encode(camera_id) for camera_id in camera_ids)

    def decode(self, rank: int) -> str:
        """Recover the canonical string ID for a valid non-padding rank."""
        if type(rank) is not int or rank < 0 or rank >= len(self.camera_ids):
            raise StableCameraIdTableError(
                f"Camera rank must be in [0, {len(self.camera_ids)}), got {rank!r}."
            )
        return self.camera_ids[rank]


@dataclass(frozen=True, slots=True)
class ReferenceViewSelection:
    """One typed reference, stable codec, selected views, and #799 provenance."""

    stable_camera_id_table: StableCameraIdTable
    selected_views: tuple[CourtViewRecord, ...]
    provenance: CourtReferenceFrameProvenance

    def __post_init__(self) -> None:
        views = tuple(self.selected_views)
        if not views:
            raise ReferenceViewSelectionError("selected_views must not be empty.")
        selected_ids = tuple(view.camera_id for view in views)
        try:
            self.stable_camera_id_table.encode_many(selected_ids)
            reference_view = validate_reference_frame_provenance(
                self.provenance,
                views,
            )
        except (StableCameraIdTableError, CourtKeypointContractError) as error:
            raise ReferenceViewSelectionError(str(error)) from error
        if self.provenance.contract.selector != CAMERA_VIEW_V2_SELECTOR:
            raise ReferenceViewSelectionError(
                "ReferenceViewSelection requires camera_view_v2 provenance."
            )
        if reference_view is None:
            raise ReferenceViewSelectionError(
                "ReferenceViewSelection must resolve exactly one reference view."
            )
        object.__setattr__(self, "selected_views", views)

    @classmethod
    def create(
        cls,
        *,
        stable_camera_id_table: StableCameraIdTable,
        selected_views: Sequence[CourtViewRecord],
        reference_camera_id: str,
    ) -> ReferenceViewSelection:
        """Create one selection through the authoritative #799 geometry API."""
        views = tuple(selected_views)
        try:
            provenance = build_reference_frame_provenance(
                views,
                reference_camera_id=reference_camera_id,
            )
        except CourtKeypointContractError as error:
            raise ReferenceViewSelectionError(str(error)) from error
        return cls(
            stable_camera_id_table=stable_camera_id_table,
            selected_views=views,
            provenance=provenance,
        )

    @property
    def selected_camera_ids(self) -> tuple[str, ...]:
        """Return selected canonical IDs in batch-local view order."""
        return tuple(view.camera_id for view in self.selected_views)

    @property
    def reference_camera_id(self) -> str:
        """Return the semantic source-of-truth reference identity."""
        value: str | None = self.provenance.reference_camera_id
        if value is None:  # guarded in __post_init__; keeps the type explicit
            raise ReferenceViewSelectionError("Reference camera ID is missing.")
        return value


__all__ = [
    "STABLE_CAMERA_ID_TABLE_SCHEMA_VERSION",
    "ReferenceViewDataError",
    "ReferenceViewSelection",
    "ReferenceViewSelectionError",
    "StableCameraIdTable",
    "StableCameraIdTableError",
]
