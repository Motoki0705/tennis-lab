"""Camera-specific prototype samples and the pinned external gallery format."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    KPR_PROMPTED,
    MAX_GALLERY_SAMPLES,
)
from src.tennis_scene.player_identity_schema import (
    validate_identity_digest,
    validate_identity_registry_fields,
)
from src.utils.inference_benchmark_inputs import read_pinned_json

GALLERY_SCHEMA = "tennis_scene.player_identity_gallery.v1"
Prototype = tuple[NDArray[np.float64], NDArray[np.bool_]]


@dataclass
class IdentityGallery:
    identity_scope: str
    registry_version: int
    registry_ids: tuple[str, ...]
    encoder: str
    feature_identity: str
    shape: tuple[int, int]
    samples: list[dict[str, list[Prototype]]]

    @classmethod
    def from_anchor(cls, scope: str, appearance: ClipAppearance) -> IdentityGallery:
        if not appearance.visible.any(axis=(1, 2)).all():
            raise ValueError("Gallery anchor requires appearance for every player")
        count, _, parts, dimension = appearance.embeddings.shape
        gallery = cls(scope, 1, tuple(f"player_{n:02d}" for n in range(1, count + 1)),
                      appearance.encoder, appearance.feature_identity, (parts, dimension), [{} for _ in range(count)])
        for row in range(count):
            gallery.add(row, appearance, row)
        return gallery

    def check_appearance(self, appearance: ClipAppearance) -> None:
        if (appearance.encoder, appearance.feature_identity, appearance.embeddings.shape[2:]) != (
            self.encoder, self.feature_identity, self.shape,
        ):
            raise ValueError("Incompatible encoder, preprocessing identity or feature dimensions in the gallery")

    def add(self, slot: int, appearance: ClipAppearance, row: int) -> tuple[str, ...]:
        added = []
        for v, camera in enumerate(appearance.camera_ids):
            valid = appearance.visible[row, v]
            if not valid.any():
                continue
            samples = self.samples[slot].setdefault(camera, [])
            if len(samples) < MAX_GALLERY_SAMPLES:
                samples.append((appearance.embeddings[row, v], valid))
                added.append(camera)
        return tuple(added)

    def prototypes(self) -> dict[str, Prototype]:
        count = len(self.registry_ids)
        cameras = sorted({camera for player in self.samples for camera in player})
        result = {}
        for camera in cameras:
            vectors: NDArray[np.float64] = np.zeros((count, *self.shape), np.float64)
            visible: NDArray[np.bool_] = np.zeros((count, self.shape[0]), bool)
            for index, player in enumerate(self.samples):
                samples = player.get(camera, [])
                if len(samples) == 1:
                    vectors[index], visible[index] = samples[0]
                elif samples:
                    summed = np.sum([sample[0] for sample in samples], axis=0)
                    norms = np.linalg.norm(summed, axis=-1)
                    valid = norms > 1e-12
                    vectors[index, valid] = summed[valid] / norms[valid, None]
                    visible[index] = valid
            result[camera] = (vectors, visible)
        return result

    def document(self) -> dict[str, Any]:
        return {
            "schema": GALLERY_SCHEMA, "schema_version": 1,
            "identity_scope": self.identity_scope,
            "registry_version": self.registry_version, "registry_ids": list(self.registry_ids),
            "encoder": self.encoder, "feature_identity": self.feature_identity,
            "shape": list(self.shape),
            "samples": [
                {camera: [{"values": x.tolist(), "visible": valid.tolist()} for x, valid in samples]
                 for camera, samples in player.items()}
                for player in self.samples
            ],
        }


def _read_prototype(record: object, shape: tuple[int, int]) -> Prototype:
    if not isinstance(record, dict) or set(record) != {"values", "visible"}:
        raise ValueError("Gallery sample requires values and visible parts")
    visible, values = np.asarray(record["visible"]), np.asarray(record["values"])
    if (visible.dtype != np.bool_ or visible.shape != (shape[0],) or not visible.any()
            or values.shape != shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all()
            or (values[~visible] != 0).any()
            or not np.allclose(np.linalg.norm(values[visible], axis=-1), 1, atol=1e-4)):
        raise ValueError("Gallery sample requires finite unit parts and masked zeros")
    return values.astype(np.float64), visible


def load_identity_gallery(path: Path, digest: str, *, identity_scope: str, encoder: str) -> IdentityGallery:
    """Open a pinned gallery for continued use in the specified video namespace."""
    document = read_pinned_json(path, digest)
    if (
        not isinstance(document, Mapping) or document.get("schema") != GALLERY_SCHEMA
        or type(document.get("schema_version")) is not int or document["schema_version"] != 1
    ):
        raise ValueError(f"Expected {GALLERY_SCHEMA} with schema_version 1: {path}")
    registry_ids = validate_identity_registry_fields(document, location="identity_gallery")
    if document["identity_scope"] != identity_scope or document.get("encoder") != encoder:
        raise ValueError("External gallery belongs to a different video scope or encoder")
    feature_identity = document.get("feature_identity")
    validate_identity_digest(feature_identity, location="identity_gallery.feature_identity")
    assert isinstance(feature_identity, str)
    shape = document.get("shape")
    if (not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
            or shape[0] != {CLIP_CACHED: 1, KPR_PROMPTED: 6}[encoder]):
        raise ValueError("Invalid external gallery feature shape")
    feature_shape = (shape[0], shape[1])
    samples = document.get("samples")
    if not isinstance(samples, list) or len(samples) != len(registry_ids):
        raise ValueError("External gallery samples must follow registry ID order")
    players = []
    for position, player in enumerate(samples):
        if not isinstance(player, dict) or not player:
            raise ValueError(f"External gallery requires cameras for {registry_ids[position]}")
        cameras = {}
        for camera, records in player.items():
            if not isinstance(camera, str) or not camera.strip() or not isinstance(records, list) \
                    or not 1 <= len(records) <= MAX_GALLERY_SAMPLES:
                raise ValueError(f"Invalid external gallery samples for {registry_ids[position]}/{camera}")
            cameras[camera] = [_read_prototype(record, feature_shape) for record in records]
        players.append(cameras)
    return IdentityGallery(identity_scope, document["registry_version"], tuple(registry_ids), encoder,
                           feature_identity, feature_shape, players)
