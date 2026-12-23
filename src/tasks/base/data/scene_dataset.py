"""Base dataset utilities for scene loading.

Provides :class:`SceneDatasetBase`, the abstract dataset that both PLCS and
BLCS concrete datasets inherit from, along with supporting dataclasses
(:class:`Scene`, :class:`TemporalWindow`, :class:`CameraSelection`, etc.).

Scenes are stored as directories containing .npy array files and .json
metadata/scalar files. Arrays are loaded via ``numpy.load`` with
``mmap_mode="r"`` for zero-copy access where possible.
"""

from __future__ import annotations

import json
import logging
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import numpy as np
from torch.utils.data import Dataset

from src.tasks.base.configuration import as_config_mapping, require_config_mapping
from src.tasks.base.data.rng import derive_seed, validate_seed
from src.utils.data.camera_sampling import camera_candidate_indices
from src.utils.data.scene_io import load_scene_payload

logger = logging.getLogger(__name__)

SampleT = TypeVar("SampleT")

#: Names listed in the warning about excluded scenes; the rest is only counted.
_MAX_LISTED_SCENES = 20


class SceneDataContractError(ValueError):
    """Raised when persisted scene metadata contradicts the scene payload."""


@dataclass(frozen=True)
class SceneDatasetConfig:
    """Configuration shared by scene datasets (split-file only).

    ``min_num_frames`` alone decides which scenes are long enough. A task whose
    ``build_sample`` cannot use scenes shorter than ``seq_len_range[0]`` must
    declare that minimum here.
    """

    scene_dir: Path
    split_file: Path
    seq_len_range: tuple[int, int]
    num_views_range: tuple[int, int]
    camera_mode: str | int
    crop_mode: Literal["random", "center"]
    min_num_frames: int
    min_num_cameras: int
    camera_candidates: tuple[int, ...] | None = None


@dataclass(frozen=True)
class SceneHeader:
    """Lightweight header for scene filtering/indexing."""

    path: Path
    meta: dict[str, Any]
    num_frames: int
    num_cameras: int


@dataclass(frozen=True)
class TemporalWindow:
    """Temporal crop window selected from a scene."""

    start: int
    end: int
    seq_len: int
    full_len: int

    @property
    def sl(self) -> slice:
        return slice(self.start, self.end)


@dataclass(frozen=True)
class CameraSelection:
    """Selected camera indices for a scene."""

    indices: tuple[int, ...]

    @property
    def primary(self) -> int:
        """Return the first selected camera index.

        This is the canonical camera to use for single-view tasks when camera
        selection is represented as a multi-view container.
        """
        if not self.indices:
            raise ValueError("CameraSelection is empty.")
        return int(self.indices[0])


@dataclass(frozen=True)
class Scene:
    """Loaded scene payload with generic accessors.

    Task-specific code should use :meth:`get_camera_array` and
    :meth:`get_array` instead of reaching into :attr:`data` directly.
    """

    path: Path
    data: dict[str, Any]
    meta: dict[str, Any]
    num_frames: int
    num_cameras: int

    def has_key(self, key: str) -> bool:
        """Check whether *key* exists in the scene payload."""
        return key in self.data

    def require_key(self, key: str) -> None:
        """Raise :class:`KeyError` if *key* is not in the payload."""
        if key not in self.data:
            available = ", ".join(sorted(self.data.keys()))
            raise KeyError(
                f"Missing key '{key}' in {self.path}. Available: {available}"
            )

    @property
    def scene_id(self) -> str | None:
        """Return the scene ID from metadata, or ``None``."""
        value = self.meta.get("scene_id")
        return str(value) if value is not None else None

    @property
    def shots(self) -> list[dict[str, Any]]:
        """Return validated shot event metadata entries from ``meta['shots']``.

        Non-dict entries are ignored. If ``meta['shots']`` is missing or not a
        list, an empty list is returned.
        """
        shots = self.meta.get("shots", [])
        if not isinstance(shots, list):
            return []
        return [s for s in shots if isinstance(s, dict)]

    @property
    def rally_length(self) -> int | None:
        """Return rally length from metadata, or ``None``."""
        value = self.meta.get("rally_length")
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def effective_num_frames(self, *candidate_lengths: int) -> int:
        """Resolve an effective frame length from scene metadata and array lengths.

        Returns the minimum positive length across ``self.num_frames`` and any
        provided candidate lengths. This is useful when metadata length and
        payload array lengths may differ.
        """
        lengths = [int(self.num_frames)]
        for n in candidate_lengths:
            if int(n) > 0:
                lengths.append(int(n))
        return min(lengths) if lengths else int(self.num_frames)

    def _camera_prefix(self, cam_idx: int) -> str:
        if cam_idx < 0 or cam_idx >= self.num_cameras:
            raise ValueError(
                f"cam_idx={cam_idx} out of range for scene with {self.num_cameras} cameras"
            )
        return f"cam_{cam_idx}_"

    def _copy_array(self, key: str) -> np.ndarray:
        self.require_key(key)
        copied: np.ndarray = np.asarray(self.data[key]).copy()
        return copied

    def _copy_temporal_array(
        self,
        key: str,
        window: TemporalWindow | None = None,
    ) -> np.ndarray:
        arr = self._copy_array(key)
        if window is None:
            return arr
        if arr.ndim == 0:
            raise ValueError(f"Key '{key}' is scalar and cannot be temporally sliced.")
        return arr[window.sl].copy()

    # ------------------------------------------------------------------
    # Generic accessors
    # ------------------------------------------------------------------

    def get_camera_array(
        self,
        cam_idx: int,
        suffix: str,
        *,
        window: TemporalWindow | None = None,
    ) -> np.ndarray:
        """Return ``cam_{cam_idx}_{suffix}`` as a copied array.

        Args:
            cam_idx: Camera index.
            suffix: Key suffix (e.g. ``"ball_uv"``, ``"human_kp_uv"``).
            window: Optional temporal window for slicing.

        Returns:
            Copied numpy array.
        """
        key = f"{self._camera_prefix(cam_idx)}{suffix}"
        return self._copy_temporal_array(key, window=window)

    def get_array(
        self,
        key: str,
        *,
        window: TemporalWindow | None = None,
    ) -> np.ndarray:
        """Return a scene-level array, optionally sliced by *window*.

        Args:
            key: Scene payload key (e.g. ``"ball_pos_norm"``, ``"position"``).
            window: Optional temporal window for slicing.

        Returns:
            Copied numpy array.
        """
        return self._copy_temporal_array(key, window=window)


class SceneDatasetBase(Dataset, Generic[SampleT]):
    """Base dataset for scene directories (npy + json format).

    Subclass __init__ follows a unified 5-step flow:

    1. ``self.hydra_cfg = config or {}``
    2. ``self.augment = augment``
    3. ``data_cfg = self._resolve_data_cfg(self.hydra_cfg)``
    4. ``self._configure_task(data_cfg)``  — override per task
    5. ``super().__init__(config=..., seed=...)``
    """

    #: Whether augmentation is enabled. Set by subclass ``__init__`` before
    #: calling ``super().__init__()``.
    augment: bool
    #: Raw Hydra config dict. Set by subclass ``__init__``.
    hydra_cfg: Any

    def __init__(
        self,
        *,
        config: SceneDatasetConfig,
        seed: int,
        rng: np.random.Generator | None = None,
        sample_local_rng: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.seed = validate_seed(seed, path="dataset seed")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"rng must be numpy.random.Generator, got {type(rng).__name__}."
            )
        self._managed_rng = np.random.default_rng(self.seed)
        self.rng = self._managed_rng if rng is None else rng
        self._sample_local_rng = bool(sample_local_rng)
        self.scene_dir = config.scene_dir

        self._validate_range(config.seq_len_range, name="seq_len_range")
        self._validate_range(config.num_views_range, name="num_views_range")

        all_paths = self._resolve_scene_files(self.scene_dir, config.split_file)
        if not all_paths:
            raise RuntimeError(f"No scenes found from split_file={config.split_file}")

        self.scene_headers: list[SceneHeader] = []
        #: Scenes of the split that this dataset never returns.
        self.excluded_scene_headers: list[SceneHeader] = []
        for header in self._index_scene_headers(all_paths):
            kept = self._passes_filters(header)
            (self.scene_headers if kept else self.excluded_scene_headers).append(header)
        self.scenes = [h.path for h in self.scene_headers]
        self._headers_by_path = {h.path: h for h in self.scene_headers}
        if not self.scenes:
            raise RuntimeError(
                "No scenes remain after filtering: "
                f"min_num_frames={self.config.min_num_frames}, "
                f"min_num_cameras={self._required_min_cameras()}"
            )
        if self.excluded_scene_headers:
            self._warn_excluded_scenes()

    def _warn_excluded_scenes(self) -> None:
        """Name the scenes that training or evaluation will not see."""
        excluded = [h.path.name for h in self.excluded_scene_headers]
        listed = ", ".join(excluded[:_MAX_LISTED_SCENES])
        if len(excluded) > _MAX_LISTED_SCENES:
            listed += f", and {len(excluded) - _MAX_LISTED_SCENES} more"
        logger.warning(
            "Excluded %d of %d scenes of %s in %s "
            "(min_num_frames=%d, min_num_cameras=%d): %s",
            len(excluded),
            len(excluded) + len(self.scenes),
            self.config.split_file,
            self.scene_dir,
            self.config.min_num_frames,
            self._required_min_cameras(),
            listed,
        )

    @staticmethod
    def _validate_range(value: tuple[int, int], *, name: str) -> None:
        if len(value) != 2:
            raise ValueError(f"{name} must have length 2, got {value}")
        lo, hi = int(value[0]), int(value[1])
        if lo <= 0 or hi <= 0:
            raise ValueError(f"{name} must contain positive integers, got {value}")
        if lo > hi:
            raise ValueError(f"{name} min must be <= max, got {value}")

    @staticmethod
    def _resolve_data_cfg(hydra_cfg: Any) -> dict[str, Any]:
        """Extract the required ``data`` section from a Hydra-style config."""
        root = as_config_mapping(hydra_cfg, path="configuration")
        return dict(require_config_mapping(root, "data", path="configuration"))

    @staticmethod
    def _parse_int_range(
        data_cfg: dict[str, Any],
        key: str,
    ) -> tuple[int, int]:
        """Parse one required ``(min, max)`` integer range from *data_cfg*."""
        if key not in data_cfg:
            raise KeyError(f"Required config key 'data.{key}' was not composed.")
        cfg = data_cfg[key]
        return (int(cfg[0]), int(cfg[1]))

    @staticmethod
    def _parse_camera_mode(
        data_cfg: dict[str, Any],
    ) -> str | int:
        """Parse the required camera selection mode from *data_cfg*."""
        if "camera_mode" not in data_cfg:
            raise KeyError("Required config key 'data.camera_mode' was not composed.")
        mode = data_cfg["camera_mode"]
        if isinstance(mode, str):
            mode = mode.lower()
        if not isinstance(mode, (str, int)):
            raise TypeError(
                f"data.camera_mode must be str or int, got {type(mode).__name__}."
            )
        return mode

    def _configure_task(self, data_cfg: dict[str, Any]) -> None:
        """Parse task-specific configuration from the data config section.

        Override in subclasses to set up task-specific attributes
        **before** the base dataset is initialized.  The default
        implementation is a no-op.
        """

    def _build_scene_dataset_config(
        self,
        *,
        scene_dir: str | Path,
        split_file: str | Path,
        data_cfg: dict[str, Any],
    ) -> SceneDatasetConfig:
        """Build a :class:`SceneDatasetConfig` for base-class initialization.

        The default implementation covers single-view tasks.  Override in
        subclasses that require different ``num_views_range``,
        ``camera_mode``, or other non-default values.
        """
        seq_len_range = self._parse_int_range(data_cfg, "seq_len_range")
        return SceneDatasetConfig(
            camera_candidates=camera_candidate_indices(data_cfg.get("camera_candidates")),
            scene_dir=Path(scene_dir),
            split_file=Path(split_file),
            seq_len_range=seq_len_range,
            num_views_range=(1, 1),
            camera_mode=self._parse_camera_mode(data_cfg),
            crop_mode="random" if self.augment else "center",
            min_num_frames=seq_len_range[0],
            min_num_cameras=1,
        )

    def _resolve_scene_files(self, scene_dir: Path, split_file: Path) -> list[Path]:
        split_path = Path(split_file)
        if not split_path.is_absolute():
            split_path = scene_dir / split_path
        if not split_path.exists():
            raise FileNotFoundError(f"Split file not found: {split_path}")

        scenes_base = scene_dir / "scenes"
        if not scenes_base.exists():
            scenes_base = scene_dir

        paths: list[Path] = []
        for line in split_path.read_text().splitlines():
            name = line.strip()
            if name:
                paths.append(scenes_base / name)
        return paths

    def _decode_meta(self, meta_raw: Any) -> dict[str, Any]:
        if hasattr(meta_raw, "item"):
            with suppress(ValueError):
                meta_raw = meta_raw.item()
        if isinstance(meta_raw, (bytes, bytearray)):
            meta_raw = meta_raw.decode("utf-8")
        if isinstance(meta_raw, str):
            try:
                meta_raw = json.loads(meta_raw)
            except json.JSONDecodeError:
                return {}
        return dict(meta_raw) if isinstance(meta_raw, dict) else {}

    def _temporal_payload_lengths(self, payload: dict[str, Any]) -> dict[str, int]:
        lengths: dict[str, int] = {}
        for key in (
            "ball_pos_norm",
            "ball_pos_world",
            "cam_0_ball_uv",
            "cam_0_human_kp_uv",
            "position",
        ):
            value = payload.get(key)
            if value is None:
                continue
            arr = np.asarray(value)
            if arr.ndim >= 1:
                lengths[key] = int(arr.shape[0])
        return lengths

    def _validate_scene_metadata(self, meta: dict[str, Any], *, path: Path) -> None:
        """Validate task-owned metadata before indexing or filtering a scene."""

    def _resolve_num_frames(
        self,
        *,
        path: Path,
        meta: dict[str, Any],
        payload: dict[str, Any],
    ) -> int:
        meta_num_raw = meta.get("num_frames")
        if type(meta_num_raw) is not int or meta_num_raw <= 0:
            raise SceneDataContractError(
                f"{path}: meta['num_frames'] must be a positive int; "
                f"got {meta_num_raw!r}."
            )
        lengths = self._temporal_payload_lengths(payload)
        incompatible = {
            key: length for key, length in lengths.items() if length < meta_num_raw
        }
        if incompatible:
            details = ", ".join(
                f"{key}={length}" for key, length in sorted(incompatible.items())
            )
            raise SceneDataContractError(
                f"{path}: meta['num_frames']={meta_num_raw} exceeds temporal "
                f"payload length(s): {details}."
            )
        return meta_num_raw

    def _extract_scene_header(self, path: Path) -> SceneHeader:
        """Extract a lightweight header from a scene directory.

        Uses :func:`load_scene_payload` (arrays are mmap-loaded, so no full
        array data is read) to determine num_frames and num_cameras.
        """
        payload = load_scene_payload(path)
        raw_meta = payload.get("meta", {})
        meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}

        self._validate_scene_metadata(meta, path=path)

        num_frames = self._resolve_num_frames(path=path, meta=meta, payload=payload)
        num_cameras = payload.get("num_cameras")
        if type(num_cameras) is not int or num_cameras < 0:
            raise SceneDataContractError(
                f"{path}: scalars['num_cameras'] must be a non-negative int; "
                f"got {num_cameras!r}."
            )

        return SceneHeader(
            path=path,
            meta=dict(meta),
            num_frames=num_frames,
            num_cameras=num_cameras,
        )

    def _index_scene_headers(self, paths: list[Path]) -> list[SceneHeader]:
        return [self._extract_scene_header(path) for path in paths]

    def _required_min_cameras(self) -> int:
        return max(
            int(self.config.min_num_cameras), int(self.config.num_views_range[0])
        )

    def _passes_filters(self, header: SceneHeader) -> bool:
        return (
            int(header.num_frames) >= int(self.config.min_num_frames)
            and int(header.num_cameras) >= self._required_min_cameras()
        )

    def __len__(self) -> int:
        return len(self.scenes)

    def seed_worker(self, *, worker_seed: int, worker_id: int) -> None:
        """Install this DataLoader worker's deterministic NumPy stream."""
        if worker_seed < 0:
            raise ValueError(f"worker_seed must be non-negative, got {worker_seed}.")
        if worker_id < 0:
            raise ValueError(f"worker_id must be non-negative, got {worker_id}.")
        seed = derive_seed(self.seed, "worker", worker_seed, worker_id)
        self._managed_rng = np.random.default_rng(seed)
        self.rng = self._managed_rng

    def _sample_seed(self, idx: int) -> int:
        resolved_idx = idx if idx >= 0 else len(self.scenes) + idx
        path = self.scenes[idx]
        try:
            scene_identity = path.relative_to(self.scene_dir).as_posix()
        except ValueError:
            scene_identity = path.as_posix()
        return int(derive_seed(self.seed, "sample", resolved_idx, scene_identity))

    def get_scene_header(self, path: Path) -> SceneHeader:
        """Return the pre-computed header for the given scene path."""
        try:
            return self._headers_by_path[path]
        except KeyError as exc:
            raise KeyError(f"Scene header not found for path: {path}") from exc

    def _load_scene(self, path: Path) -> Scene:
        header = self.get_scene_header(path)
        payload = load_scene_payload(path)
        return Scene(
            path=path,
            data=payload,
            meta=dict(header.meta),
            num_frames=int(header.num_frames),
            num_cameras=int(header.num_cameras),
        )

    def select_camera(self, scene: Scene) -> int:
        """Select a single camera index for ``scene`` using dataset config.

        This is equivalent to calling ``select_cameras(..., num_views_range=(1,1))``
        and returning the primary camera.
        """
        return self.select_cameras(scene, num_views_range=(1, 1)).primary

    def select_cameras(
        self,
        scene: Scene,
        *,
        num_views_range: tuple[int, int] | None = None,
        camera_mode: str | int | None = None,
    ) -> CameraSelection:
        """Select one or more camera indices for ``scene``.

        Args:
            scene: Loaded scene.
            num_views_range: Inclusive range ``(min_views, max_views)``. If
                omitted, ``self.config.num_views_range`` is used.
            camera_mode: Camera selection policy. If omitted,
                ``self.config.camera_mode`` is used.

        Returns:
            A ``CameraSelection`` containing unique camera indices.

        Raises:
            ValueError: If the requested view range is invalid or the scene does
                not have enough cameras.
        """
        view_range = num_views_range or self.config.num_views_range
        self._validate_range(view_range, name="num_views_range")
        min_views, max_views = int(view_range[0]), int(view_range[1])

        if scene.num_cameras < min_views:
            raise ValueError(
                f"Scene {scene.path} has {scene.num_cameras} cameras, but min_views={min_views}"
            )

        explicit = camera_candidate_indices(
            self.config.camera_candidates, capacity=scene.num_cameras
        )
        candidates = tuple(range(scene.num_cameras)) if explicit is None else explicit
        if explicit is not None and len(candidates) < max_views:
            raise ValueError(
                "camera_candidates cannot provide the requested num_views_range."
            )
        nmax = min(max_views, len(candidates))
        n = int(self.rng.integers(min_views, nmax + 1))
        mode = self.config.camera_mode if camera_mode is None else camera_mode

        if mode == "random":
            selected = self.rng.choice(candidates, size=n, replace=False)
            return CameraSelection(indices=tuple(int(i) for i in selected.tolist()))

        if mode == "first":
            return CameraSelection(indices=candidates[:n])

        primary = 0
        if isinstance(mode, int) or isinstance(mode, str) and mode.isdigit():
            primary = int(mode)
        if primary not in candidates:
            raise ValueError("Primary camera is outside camera_candidates.")

        if n == 1:
            return CameraSelection(indices=(primary,))

        remaining = [i for i in candidates if i != primary]
        sampled = self.rng.choice(np.asarray(remaining), size=n - 1, replace=False)
        indices = (primary, *[int(i) for i in sampled.tolist()])
        return CameraSelection(indices=indices)

    def select_window(
        self,
        scene: Scene,
        *,
        full_len: int | None = None,
        seq_len_range: tuple[int, int] | None = None,
        crop_mode: Literal["random", "center"] | None = None,
    ) -> TemporalWindow:
        """Select a temporal window from ``scene`` using range-based sampling.

        Args:
            scene: Loaded scene.
            full_len: Effective sequence length to sample from. If omitted,
                ``scene.num_frames`` is used.
            seq_len_range: Inclusive range ``(min_seq_len, max_seq_len)``. If
                omitted, ``self.config.seq_len_range`` is used.
            crop_mode: ``"random"`` or ``"center"``. If omitted,
                ``self.config.crop_mode`` is used.

        Returns:
            A ``TemporalWindow`` describing the selected crop.

        Raises:
            ValueError: If the scene is shorter than the minimum sequence length
                or if arguments are invalid.
        """
        seq_range = seq_len_range or self.config.seq_len_range
        self._validate_range(seq_range, name="seq_len_range")
        min_seq, max_seq = int(seq_range[0]), int(seq_range[1])
        mode = self.config.crop_mode if crop_mode is None else crop_mode
        if mode not in ("random", "center"):
            raise ValueError(f"Unsupported crop_mode={mode}")

        full = int(scene.num_frames if full_len is None else full_len)
        if full < min_seq:
            raise ValueError(
                f"Scene too short for seq_len_range {seq_range}: full_len={full}, path={scene.path}"
            )

        actual_max = min(max_seq, full)
        seq_len = int(self.rng.integers(min_seq, actual_max + 1))

        if seq_len >= full:
            start = 0
        else:
            max_start = full - seq_len
            if mode == "random":
                start = int(self.rng.integers(0, max_start + 1))
            else:
                start = max_start // 2
        end = start + seq_len
        return TemporalWindow(start=start, end=end, seq_len=seq_len, full_len=full)

    def build_sample(self, scene: Scene) -> SampleT:
        """Build a task-specific sample from a loaded Scene."""
        raise NotImplementedError

    def augment_sample(self, sample: SampleT) -> SampleT:
        """Apply task-specific augmentation to a built sample.

        Override in subclasses that need augmentation.  The default
        implementation returns the sample unchanged.
        """
        return sample

    def __getitem__(self, idx: int) -> SampleT:
        if not self._sample_local_rng or self.rng is not self._managed_rng:
            scene = self._load_scene(self.scenes[idx])
            sample = self.build_sample(scene)
            return self.augment_sample(sample)

        worker_rng = self._managed_rng
        sample_rng = np.random.default_rng(self._sample_seed(idx))
        self.rng = sample_rng
        try:
            scene = self._load_scene(self.scenes[idx])
            sample = self.build_sample(scene)
            return self.augment_sample(sample)
        finally:
            self.rng = worker_rng
