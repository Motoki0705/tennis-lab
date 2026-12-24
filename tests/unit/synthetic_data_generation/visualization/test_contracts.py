"""Tests for synthetic dataset visualization request contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from src.synthetic_data_generation.visualization.configuration import (
    build_visualization_request,
)
from src.synthetic_data_generation.visualization.contracts import (
    DatasetVisualizationDomain,
    DatasetVisualizationRequest,
)
from src.utils.configuration import PathContractError
from src.utils.configuration.catalog import boundary_contracts


def _dataset_root(tmp_path: Path, domain: str) -> Path:
    root = tmp_path / "scenes" / "scene-0" / "datasets" / domain
    root.mkdir(parents=True)
    return root


def test_court_request_requires_only_explicit_trajectory_id(tmp_path: Path) -> None:
    request = DatasetVisualizationRequest(
        domain=DatasetVisualizationDomain.COURT,
        dataset_root=_dataset_root(tmp_path, "court"),
        output_video=tmp_path / "court.mp4",
        trajectory_id="orbit-0",
        logical_scene_id=None,
        camera_id=None,
        fps=30.0,
        crf=17,
        history_frames=12,
    )

    assert request.metadata_path == tmp_path / "court.json"

    with pytest.raises(ValueError, match="does not accept"):
        DatasetVisualizationRequest(
            domain=DatasetVisualizationDomain.COURT,
            dataset_root=request.dataset_root,
            output_video=tmp_path / "invalid.mp4",
            trajectory_id="orbit-0",
            logical_scene_id="scene-0",
            camera_id=None,
            fps=30.0,
            crf=17,
            history_frames=12,
        )


def test_request_rejects_output_inside_dataset_or_existing_output(
    tmp_path: Path,
) -> None:
    root = _dataset_root(tmp_path, "court")
    with pytest.raises(ValueError, match="outside the dataset"):
        DatasetVisualizationRequest(
            domain=DatasetVisualizationDomain.COURT,
            dataset_root=root,
            output_video=root / "preview.mp4",
            trajectory_id="orbit-0",
            logical_scene_id=None,
            camera_id=None,
            fps=30.0,
            crf=17,
            history_frames=12,
        )

    output = tmp_path / "existing.mp4"
    output.touch()
    with pytest.raises(FileExistsError, match="already exists"):
        DatasetVisualizationRequest(
            domain=DatasetVisualizationDomain.COURT,
            dataset_root=root,
            output_video=output,
            trajectory_id="orbit-0",
            logical_scene_id=None,
            camera_id=None,
            fps=30.0,
            crf=17,
            history_frames=12,
        )


def _visualization_config(tmp_path: Path) -> DictConfig:
    _dataset_root(tmp_path / "runtime-data", "court")
    visualization: dict[str, object] = {
        "domain": "court",
        "dataset_root": "scenes/scene-0/datasets/court",
        "output_video": "previews/court.mp4",
        "trajectory_id": "orbit-0",
        "logical_scene_id": None,
        "camera_id": None,
        "fps": 24.0,
        "crf": 19,
        "history_frames": 0,
    }
    return OmegaConf.create(
        {
            "roots": {
                "project_root": str(tmp_path),
                "data_root": "runtime-data",
                "checkpoint_root": "ckpt",
                "artifact_root": "artifacts",
                "output_root": "runtime-output",
                "cache_root": ".cache",
                "external_asset_root": "third_party",
            },
            "visualization": visualization,
        }
    )


@pytest.mark.parametrize("domain", ["blcs", "plcs"])
def test_hydra_rejects_retired_compact_domains(tmp_path: Path, domain: str) -> None:
    config = _visualization_config(tmp_path)
    config.visualization.domain = domain
    with pytest.raises(ValueError, match=r"visualization\.domain must be court"):
        build_visualization_request(config)


@pytest.mark.parametrize("field", ["dataset_root", "output_video"])
def test_hydra_boundary_rejects_absolute_path_bypass_of_configured_roots(
    tmp_path: Path,
    field: str,
) -> None:
    config = _visualization_config(tmp_path)
    config.visualization[field] = str(tmp_path / f"outside-{field}")
    with pytest.raises(PathContractError, match="must be relative"):
        build_visualization_request(config)


def test_catalog_exposes_visualization_fields_and_path_roles() -> None:
    boundary = next(
        contract
        for contract in boundary_contracts()
        if contract.boundary_id
        == "src.synthetic_data_generation.scripts.visualize_dataset:main"
    )

    assert (
        "src.synthetic_data_generation.visualization.contracts."
        "DatasetVisualizationConfiguration" in boundary.authority_symbols
    )
    assert any(
        "DatasetVisualizationConfiguration.dataset_root" in path
        for path in boundary.field_paths
    )
    assert any("path-role:data" in value for value in boundary.path_role_authorities)
    assert any("path-role:output" in value for value in boundary.path_role_authorities)
