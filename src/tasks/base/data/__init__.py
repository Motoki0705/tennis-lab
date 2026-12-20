"""Base data abstractions shared across tasks."""

from src.tasks.base.data.chunk_manager import (
    ChunkGenerator,
    ChunkInfo,
    ChunkManager,
    ChunkState,
)
from src.tasks.base.data.dataset_writer import BaseDatasetWriter
from src.tasks.base.data.reference_view import (
    STABLE_CAMERA_ID_TABLE_SCHEMA_VERSION,
    ReferenceViewDataError,
    ReferenceViewSelection,
    ReferenceViewSelectionError,
    StableCameraIdTable,
    StableCameraIdTableError,
)
from src.tasks.base.data.scene_dataset import (
    CameraSelection,
    Scene,
    SceneDataContractError,
    SceneDatasetBase,
    SceneDatasetConfig,
    SceneHeader,
    TemporalWindow,
)

__all__ = [
    "ChunkGenerator",
    "ChunkInfo",
    "ChunkManager",
    "ChunkState",
    "BaseDatasetWriter",
    "CameraSelection",
    "Scene",
    "SceneDataContractError",
    "SceneDatasetBase",
    "SceneHeader",
    "SceneDatasetConfig",
    "STABLE_CAMERA_ID_TABLE_SCHEMA_VERSION",
    "TemporalWindow",
    "ReferenceViewDataError",
    "ReferenceViewSelection",
    "ReferenceViewSelectionError",
    "StableCameraIdTable",
    "StableCameraIdTableError",
]
