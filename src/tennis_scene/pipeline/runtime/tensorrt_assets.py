"""Bind declared TensorRT model assets to the scene cache and model runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.utils.device import resolve_device
from src.utils.models.tensorrt_artifacts import (
    EXPORT_MANIFEST,
    EngineBundle,
    ExportManifest,
    TensorSpec,
)
from src.utils.models.tensorrt_runtime import engine_environment, tensorrt_module


def engine_rebuild_hint(root: Path) -> str:
    return (
        f"Move any existing bundle at {root} aside and run "
        "`.venv/bin/python -m src.tennis_scene.scripts.tensorrt prepare` to rebuild the scene defaults. "
        "For a custom bundle, use the export and build commands in src/tennis_scene/pipeline/README.md."
    )


def read_engine_export(root: Path) -> ExportManifest:
    """Read bindings used to select explicit fixed-shape engines."""
    try:
        manifest: ExportManifest = ExportManifest.model_validate_json((root / EXPORT_MANIFEST).read_bytes())
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{error}. {engine_rebuild_hint(root)}") from error
    return manifest


@dataclass(frozen=True)
class TensorRTModel:
    model: str
    assets: Mapping[str, Path]
    settings: dict[str, Any]
    inputs: dict[str, TensorSpec]
    outputs: dict[str, TensorSpec]
    batch_multiplier: int = 1
    fixed_batch: bool = False

    def bind(self, root: Path, *, device: str, batch_size: int, require_environment: bool = False) -> EngineBundle:
        """Bind on-disk artifacts without requiring a CUDA context for identity construction."""
        def digest(path: Path) -> str:
            return str(file_identity(path)["sha256"])

        try:
            bundle = EngineBundle.read(root, digest=digest)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{error}. {engine_rebuild_hint(root)}") from error
        except ValueError as error:
            raise ValueError(f"{error}. {engine_rebuild_hint(root)}") from error
        bundle = bundle.for_model(
            model=self.model, settings=self.settings,
            sources={name: digest(path) for name, path in self.assets.items()},
            inputs=self.inputs, outputs=self.outputs,
        )
        for name, profile in bundle.engine.profiles.items():
            if not self.fixed_batch:
                profile.require((self.batch_multiplier, *profile.optimum[1:]), tensor=name)
            profile.require(
                (self.batch_multiplier * batch_size, *profile.optimum[1:]), tensor=name
            )
        if require_environment:
            current = engine_environment(resolve_device(device), tensorrt_module())
            try:
                bundle.require_environment(current)
            except ValueError as error:
                raise ValueError(f"{error}. {engine_rebuild_hint(root)}") from error
        return bundle


def tensorrt_identity(
    bundles: tuple[EngineBundle, ...], *, batch_size: int
) -> tuple[dict[str, Path], dict[str, Any]]:
    return (
        {
            f"engine_{index}/{path.name}": path
            for index, bundle in enumerate(bundles)
            for path in bundle.files
        },
        {
            "backend": "tensorrt",
            "precision": "fp16",
            "batch_size": batch_size,
            "engines": [bundle.engine.model_dump(mode="json") for bundle in bundles],
        },
    )
