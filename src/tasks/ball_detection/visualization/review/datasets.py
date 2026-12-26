"""Read-only catalog of source datasets. User requests select enumerated IDs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import DATASET_LABELS, DATASETS
from src.tasks.ball_detection.data.datasets.integrity import MANIFEST, parse_json
from src.tasks.ball_detection.data.datasets.reader import (
    CLIPS_FILE,
    SPLITS_FILE,
    BallDataset,
    Splits,
    open_dataset,
)
from src.tasks.ball_detection.data.types import FrameLabel
from src.tasks.ball_detection.visualization.io.store_frames import StoreSceneFrames
from src.tasks.ball_detection.visualization.review.quality import BallReviewIndex
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.utils.checksum import FileIntegrityError
from src.utils.data.verification import file_version

SceneMode = Literal["temporal"]

#: Scene ids are opaque to the HTTP layer; the service splits them back into
#: ``(dataset, local)`` before resolving them through the catalog.
SCENE_SEPARATOR: Final = "::"


@dataclass(frozen=True, slots=True)
class BallDatasetSpec:
    """Static description of one browsable dataset source."""

    id: str
    label: str
    relative: str
    mode: SceneMode
    pose_approved: bool = False


class BallDatasetCatalogError(ValueError):
    """Raised when a dataset, scene, or frame reference cannot be resolved."""


class SceneFrames(Protocol):
    """Dense frame accessor for one resolved scene."""

    @property
    def mode(self) -> SceneMode:
        """Return the dataset sampling mode this scene belongs to."""
        ...

    @property
    def frames(self) -> int:
        """Number of addressable frame positions in the scene."""
        ...

    def name(self, index: int) -> str:
        """Return the display name of one frame position."""
        ...

    def original_size(self, index: int) -> tuple[int, int]:
        """Return ``(width, height)`` of the original frame."""
        ...

    def read_rgb(self, index: int) -> NDArray[np.uint8]:
        """Return the frame as an ``(H, W, 3)`` uint8 RGB array."""
        ...

    def read_jpeg(self, index: int) -> bytes:
        """Return the original stored JPEG bytes."""
        ...

    def labels(self, index: int) -> tuple[FrameLabel, ...]:
        """Return every ball annotation for one frame position."""
        ...

    def annotated(self, index: int) -> bool:
        """Return whether the frame was processed."""
        ...

    def supervised(self, index: int) -> bool:
        """Return whether the observed-only target is trusted for scoring."""
        ...


def _require_within(path: Path, root: Path, *, what: str) -> Path:
    """Return ``path`` resolved, refusing anything outside ``root``."""
    resolved = path.resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise BallDatasetCatalogError(
            f"{what} {path} resolves outside the dataset root {root}; refusing "
            "to read it."
        )
    return resolved


@dataclass(frozen=True, slots=True)
class SceneRef:
    """One catalogued scene before its frames are materialised."""

    dataset_id: str
    local_id: str
    label: str
    frames: int
    clip_id: str

    @property
    def id(self) -> str:
        """Return the opaque scene id consumed by the HTTP layer."""
        return f"{self.dataset_id}{SCENE_SEPARATOR}{self.local_id}"

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON item for the scene-list endpoint."""
        return {"id": self.id, "label": self.label, "frames": self.frames}


@dataclass(frozen=True, slots=True)
class DatasetEntry:
    """Availability summary for one dataset source."""

    spec: BallDatasetSpec
    root: Path
    available: bool
    count: int
    max_scene_frames: int
    reason: str | None
    warnings: tuple[str, ...] = ()
    overview: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON payload for the catalog endpoint."""
        payload: dict[str, Any] = {
            "id": self.spec.id,
            "label": self.spec.label,
            "path": str(self.root),
            "mode": self.spec.mode,
            "available": self.available,
            "count": self.count,
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.warnings:
            payload["warnings"] = list(self.warnings)
        if self.overview is not None:
            payload["overview"] = self.overview
        return payload


def _natural_key(relative: str) -> tuple[tuple[int, object], ...]:
    """Return a sort key that orders ``Clip2`` before ``Clip10``."""
    key: list[tuple[int, object]] = []
    for part in Path(relative).parts:
        stem = part.rstrip("0123456789")
        suffix = part[len(stem) :]
        key.append((0, stem))
        if suffix:
            key.append((1, int(suffix)))
    return tuple(key)


class BallDatasetCatalog:
    """Enumerate the ball-detection datasets, scenes, and frames read-only."""

    def __init__(
        self,
        data_root: str | Path,
        *,
        play_poses: Path | None = None,
        browsing: bool = False,
    ) -> None:
        self.data_root = Path(data_root).expanduser()
        self.play_poses = play_poses
        self.browsing = browsing
        self._open_locks = {name: RLock() for name in (*DATASETS, "pose")}
        self._refs: dict[str, tuple[SceneRef, ...]] = {}
        self._ref_index: dict[str, dict[str, SceneRef]] = {}
        # The availability reason is part of the cache: a dataset that cannot be
        # served must keep reporting *why* on every catalog call, and only an
        # explicit ``refresh()`` may drop it.
        self._reasons: dict[str, str] = {}
        self._warnings: dict[str, tuple[str, ...]] = {}
        self._ball_stores: dict[str, BallDataset] = {}
        self._reviews: dict[str, BallReviewIndex] = {}
        self._overviews: dict[str, dict[str, Any]] = {}
        self._specs: tuple[BallDatasetSpec, ...] | None = None

    # -------------------------------------------------------------- refresh

    def refresh(self) -> None:
        """Drop every cached discovery result so the next call rescans disk.

        Data roots gain clips and checkpoints, so the review UI must not serve a
        permanently cached listing.  Annotations are re-read lazily by
        :meth:`resolve`, which means a refreshed catalog also drops stale labels.
        """
        self._refs.clear()
        self._ref_index.clear()
        self._reasons.clear()
        self._warnings.clear()
        self._ball_stores.clear()
        self._reviews.clear()
        self._overviews.clear()
        self._specs = None

    # ----------------------------------------------------------- discovery

    def specs(self) -> tuple[BallDatasetSpec, ...]:
        """Keep broken datasets visible with the reason opening failed."""
        if self._specs is None:
            root = self.data_root / "ball_detection"
            self._specs = tuple(
                BallDatasetSpec(
                    name,
                    DATASET_LABELS[name],
                    f"ball_detection/{name}",
                    "temporal",
                )
                for name in DATASETS
                if (root / name).is_dir()
            )
            if self.play_poses is not None:
                self._specs = (
                    BallDatasetSpec(
                        f"pose-approved/{self.play_poses.name}",
                        f"Pose承認済み ({self.play_poses.name})",
                        "",
                        "temporal",
                        pose_approved=True,
                    ),
                    *self._specs,
                )
        return self._specs

    def root_of(self, spec: BallDatasetSpec) -> Path:
        """Return the absolute root directory of one dataset source."""
        if spec.pose_approved:
            store = self._ball_stores.get(spec.id)
            if store is not None:
                return Path(store.root)
            assert self.play_poses is not None
            return self.play_poses
        return (self.data_root / spec.relative).resolve()

    def spec(self, dataset_id: str) -> BallDatasetSpec:
        """Return the dataset spec for ``dataset_id`` or fail loudly."""
        for spec in self.specs():
            if spec.id == dataset_id:
                return spec
        known = ", ".join(spec.id for spec in self.specs())
        raise BallDatasetCatalogError(
            f"Unknown dataset {dataset_id!r}; expected one of [{known}]."
        )

    def browse_entries(self) -> tuple[list[dict[str, Any]], list[object]]:
        """Read split sizes only. Full inventory and row checks run on selection."""
        items: list[dict[str, Any]] = []
        versions: list[object] = []
        for spec in self.specs():
            root = self.root_of(spec)
            item: dict[str, Any] = dict(id=spec.id, label=spec.label, path=str(root),
                                        mode=spec.mode, available=False, count=0)
            try:
                if spec.pose_approved:
                    assert self.play_poses is not None
                    versions.append(file_version(self.play_poses / "manifest.json"))
                    refs, reason = self._scene_refs(spec)
                    if reason:
                        raise ValueError(reason)
                    count = len(refs)
                    source = self.store(spec.id).dataset
                else:
                    root = _require_within(root, self.data_root, what="ball dataset")
                    for name in (MANIFEST, CLIPS_FILE, SPLITS_FILE):
                        path = root / name
                        if path.is_symlink() or not path.is_file():
                            raise ValueError(f"Missing or non-regular file: {path}")
                        versions.append((path, file_version(path)))
                    splits = Splits.model_validate(parse_json((root / SPLITS_FILE).read_bytes()))
                    count = len(splits.by_clip())
                    source = spec.id
                if not count:
                    raise ValueError("No clips in dataset")
                item.update(available=True, count=count, source=source)
            except (OSError, ValueError, KeyError, TypeError, FileIntegrityError) as error:
                item["reason"] = str(error)
            items.append(item)
        return items, versions

    def entries(self) -> list[DatasetEntry]:
        """Return one availability summary per dataset source."""
        entries: list[DatasetEntry] = []
        for spec in self.specs():
            refs, reason = self._scene_refs(spec)
            entries.append(
                DatasetEntry(
                    spec=spec,
                    root=self.root_of(spec),
                    available=reason is None and bool(refs),
                    count=len(refs),
                    max_scene_frames=max((ref.frames for ref in refs), default=0),
                    reason=reason,
                    warnings=self._warnings.get(spec.id, ()),
                    overview=self.overview(spec.id) if reason is None else None,
                )
            )
        return entries

    def refs(self, dataset_id: str) -> tuple[SceneRef, ...]:
        """Return the cached scene references for one dataset."""
        return self._scene_refs(self.spec(dataset_id))[0]

    def scene_ref(self, dataset_id: str, local_id: str) -> SceneRef:
        """Return one catalogued scene reference."""
        self._scene_refs(self.spec(dataset_id))
        ref = self._ref_index.get(dataset_id, {}).get(local_id)
        if ref is None:
            raise BallDatasetCatalogError(
                f"Unknown scene {local_id!r} for dataset {dataset_id!r}."
            )
        return ref

    def _scene_refs(
        self, spec: BallDatasetSpec
    ) -> tuple[tuple[SceneRef, ...], str | None]:
        with self._open_locks["pose" if spec.pose_approved else spec.id]:
            return self._open_once(spec)

    def _open_once(self, spec: BallDatasetSpec) -> tuple[tuple[SceneRef, ...], str | None]:
        cached = self._refs.get(spec.id)
        if cached is not None:
            # The reason travels with the cache so a second catalog call cannot
            # silently claim a broken dataset is fine.
            return cached, self._reasons.get(spec.id)
        refs, reason = self._ball_refs(spec)
        self._refs[spec.id] = refs
        self._ref_index[spec.id] = {ref.local_id: ref for ref in refs}
        if reason is not None:
            self._reasons[spec.id] = reason
        return refs, reason

    def _ball_refs(
        self, spec: BallDatasetSpec
    ) -> tuple[tuple[SceneRef, ...], str | None]:
        approved: set[str] | None = None
        try:
            if spec.pose_approved:
                assert self.play_poses is not None
                _require_within(self.play_poses, self.data_root, what="pose dataset")
                poses = PlayerPoseStore.open(self.play_poses, self.data_root)
                store = poses.dataset
                approved = {
                    key
                    for key, entry in poses.clips.items()
                    if entry["pose_status"] == "approved"
                }
                if not approved:
                    raise ValueError("No approved pose clips exist")
            else:
                root = self.data_root / spec.relative
                _require_within(root, self.data_root, what="ball dataset")
                store = open_dataset(root)
            review = BallReviewIndex(store)
            if not self.browsing:
                self._overviews[spec.id] = review.overview(approved)
            self._reviews[spec.id] = review
        except (OSError, ValueError, KeyError, TypeError, FileIntegrityError) as error:
            return (), str(error)
        self._ball_stores[spec.id] = store
        return tuple(
            SceneRef(
                dataset_id=spec.id,
                local_id=clip.clip_id,
                label=f"{clip.clip_id} [{store.split_of(clip.clip_id)}]",
                frames=clip.frame_count,
                clip_id=clip.clip_id,
            )
            for clip in sorted(store.clips, key=lambda clip: _natural_key(clip.clip_id))
            if approved is None or clip.clip_id in approved
        ), None

    def store_clip(self, dataset_id: str, local_id: str) -> tuple[BallDataset, str]:
        """Resolve annotation access through the same catalog as RGB/GT."""
        ref = self.scene_ref(dataset_id, local_id)
        return self._ball_stores[dataset_id], ref.clip_id

    def store(self, dataset_id: str) -> BallDataset:
        """Return a discovered store, refusing unavailable datasets."""
        self.refs(dataset_id)
        if dataset_id not in self._ball_stores:
            raise BallDatasetCatalogError(
                self._reasons.get(dataset_id, "Store unavailable")
            )
        return self._ball_stores[dataset_id]

    def resolve(self, dataset_id: str, local_id: str) -> StoreSceneFrames:
        """Resolve one catalogued store clip to its frame accessor."""
        ref = self.scene_ref(dataset_id, local_id)
        store = self._ball_stores[dataset_id]
        return StoreSceneFrames(store, self.review(dataset_id).read(ref.clip_id))

    def review(self, dataset_id: str) -> BallReviewIndex:
        self.store(dataset_id)
        return self._reviews[dataset_id]

    def overview(self, dataset_id: str) -> dict[str, Any]:
        index = self.review(dataset_id)
        if dataset_id not in self._overviews:
            approved = ({ref.clip_id for ref in self.refs(dataset_id)}
                        if self.spec(dataset_id).pose_approved else None)
            self._overviews[dataset_id] = index.overview(approved)
        return self._overviews[dataset_id]

def split_scene_id(scene: str) -> tuple[str, str]:
    """Split an opaque scene id into ``(dataset_id, local_id)``."""
    dataset_id, separator, local_id = str(scene).partition(SCENE_SEPARATOR)
    if not separator or not dataset_id or not local_id:
        raise BallDatasetCatalogError(
            f"Scene id {scene!r} must look like '<dataset>{SCENE_SEPARATOR}<scene>'."
        )
    return dataset_id, local_id


__all__ = [
    "SCENE_SEPARATOR",
    "BallDatasetCatalog",
    "BallDatasetCatalogError",
    "BallDatasetSpec",
    "StoreSceneFrames",
    "DatasetEntry",
    "SceneFrames",
    "SceneMode",
    "SceneRef",
    "split_scene_id",
]
