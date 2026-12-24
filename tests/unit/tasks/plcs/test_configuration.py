"""PLCS strict configuration contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, open_dict

from src.tasks.plcs.configuration import (
    PLCSAnalysisRuntimeConfig,
    PLCSTrainingConfig,
)
from src.tasks.plcs.generate_dataset.config import (
    PLCSGenerationConfig,
    resolve_generation_paths,
)
from src.utils.configuration import (
    PathContractError,
    PathRole,
)
from src.utils.paths import PROJECT_ROOT


def _config(tmp_path: Path, config_name: str) -> DictConfig:
    config_dir = PROJECT_ROOT / "src/tasks/plcs/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(config_name=config_name)
    # Resolve the real scene fragment under a test root even if repository data is archived.
    config.paths.data_root = str(tmp_path / "data")
    return config


def test_training_rejects_legacy_output_root_prefix(tmp_path: Path) -> None:
    config = _config(tmp_path, "train")
    with open_dict(config):
        config.run.output_dir = "outputs/legacy"

    with pytest.raises(PathContractError, match="root-prefixed or legacy fragment"):
        PLCSTrainingConfig.from_config(config)


def test_generation_output_is_explicitly_data_root_relative(tmp_path: Path) -> None:
    runtime = PLCSGenerationConfig.from_config(_config(tmp_path, "generate_dataset"))

    assert runtime.OUTPUT_ROLE is PathRole.DATA
    assert runtime.output_dir == tmp_path / "data/plcs/single_object"
    assert runtime.external_assets.smplh_model_path == (PROJECT_ROOT / "ckpt/body_models/smplh").resolve()


def test_body_model_root_is_independent_of_training_checkpoint_root(tmp_path: Path) -> None:
    runtime = PLCSTrainingConfig.from_config(_config(tmp_path, "train"))
    assert runtime.shared.resolver.roots.checkpoint_root == (PROJECT_ROOT / "outputs").resolve()
    assert runtime.shared.resolver.roots.external_asset_root == (PROJECT_ROOT / "ckpt").resolve()


def test_generation_regressor_follows_external_body_model_root(tmp_path: Path) -> None:
    cfg = _config(tmp_path, "generate_dataset")
    cfg.paths.external_asset_root = str(tmp_path / "licensed-models")
    runtime = PLCSGenerationConfig.from_config(cfg)
    assert runtime.external_assets.smplh_model_path == tmp_path / "licensed-models/body_models/smplh"
    assert runtime.external_assets.coco17_regressor_path == tmp_path / "licensed-models/body_models/gvhmr/smpl_coco17_J_regressor.pt"


@pytest.mark.parametrize("config_name", ["generate_dataset", "train_chunked", "train_chunked_gan"])
def test_motion_files_are_read_from_the_data_root(tmp_path: Path, config_name: str) -> None:
    resolved = resolve_generation_paths(_config(tmp_path, config_name))
    paths = [Path(path) for source in resolved.motion_sources.values() for path in source.paths]
    assert paths
    assert all(path.parent == tmp_path / "data/ACCAD" for path in paths)


def test_analysis_output_is_explicitly_output_root_relative(tmp_path: Path) -> None:
    runtime = PLCSAnalysisRuntimeConfig.angle_velocity(
        _config(tmp_path, "analyze_angle_velocity")
    )

    assert runtime.OUTPUT_ROLE is PathRole.OUTPUT
    assert (
        runtime.output_dir.parent
        == (PROJECT_ROOT / "outputs/plcs/analyze/angle_velocity").resolve()
    )
    assert runtime.result_path is not None
    assert runtime.result_path.parent == runtime.output_dir
