"""ConvNeXt and temporal ball detection training contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from src.tasks.ball_detection.data.windows.dataset import (
    FrozenBallWindowDataset,
    collate_window_samples,
)
from src.tasks.ball_detection.model_io.mdd_heatmap import MDDHeatmapAdapter
from src.tasks.ball_detection.model_io.mdd_temporal import (
    build_temporal_model,
    restore_temporal_model,
    temporal_forward,
)
from src.tasks.ball_detection.models.mdd import DeepMDDQueryDetector
from src.tasks.ball_detection.training.temporal.configuration import load_model_config
from src.tasks.ball_detection.training.temporal.packs import supervised_loss_sum
from tests.integration.tasks.ball_detection.convnext_contracts import CONVNEXT
from tests.support.model_contracts.parameters import (
    OptimizerContract,
    ParameterContract,
    names_under,
)
from tests.support.model_contracts.registry import ModelFamily
from tests.support.tasks.ball_detection.temporal import prepare_fixture

CONFIG_DIR = Path("src/tasks/ball_detection/configs")
STANDALONE_MODELS = {
    "mdd_pose": "mdd_pose",
    "mdd_query": "mdd_pose",
    "mdd_dpt_pretrain": "mdd_dpt_pretrain",
    "mdd_dpt_convnext_v2": "mdd_dpt_pretrain",
    "mdd_dpt_fasternet": "mdd_dpt_pretrain",
    "mdd_dpt_rgb_mdd": "mdd_dpt_pretrain",
}
TEMPORAL_ARCHITECTURES = {
    "mdd_dpt_heatmap": "dpt",
    "mdd_temporal_query": "query",
    "mdd_mhc_query": "query",
}


@dataclass
class LoopInputs:
    architecture: str
    manifest: Path


def _compose(root: Path, gan: bool, selector: str) -> DictConfig:
    assert not gan, "Temporal models use their supervised objective"
    with initialize_config_dir(config_dir=str(CONFIG_DIR.resolve()), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[f"model={selector}", f"paths.data_root={root}"],
        )
    config.model.stem_channels = [4, 4, 8, 8]
    config.model.mixed_channels = [8, 16]
    config.model.residual_blocks = [0, 1, 1, 1, 1, 1]
    config.model.dim, config.model.heads, config.model.layers = 16, 2, 1
    config.model.dropout = 0.0
    config.model.decoder_channels, config.model.ffn_dim = 8, 64
    if selector == "mdd_mhc_query":
        config.model.dim, config.model.heads, config.model.ffn_dim = 64, 1, 192
        config.model.frames = 32
    return config


def _build(config: DictConfig) -> tuple[Any, LoopInputs]:
    root = Path(config.paths.data_root)
    prepared = prepare_fixture(root / "temporal")
    model_file = root / "model.yaml"
    model_file.write_text(OmegaConf.to_yaml(config.model))
    architecture = TEMPORAL_ARCHITECTURES[config.model.name]
    model = build_temporal_model(load_model_config(model_file, architecture))
    return model, LoopInputs(architecture, prepared / "train_T32.json")


def _batch(config: DictConfig) -> Any:
    dataset = FrozenBallWindowDataset(
        Path(config.paths.data_root) / "temporal/prepared/train_T32.json", split="train"
    )
    return collate_window_samples([dataset[0]])


def _prediction(model: Any, batch: Any) -> Any:
    return temporal_forward(model, batch["rgb"], batch["timestamps"])


def _result(model: Any, batch: Any) -> Any:
    output = _prediction(model, batch)
    loss, count = supervised_loss_sum(
        output, batch, sigma_ratio=0.012, gamma=2.0,
        coordinates=isinstance(model, DeepMDDQueryDetector),
    )
    assert count > 0
    return {"loss": loss / count, "outputs": output}


def parameter_contract(model: Any) -> Any:
    all_names = frozenset(dict(model.named_parameters()))
    is_query = isinstance(model, DeepMDDQueryDetector)
    unused = frozenset() if is_query else names_under(model, "decoder.fusion_blocks.3.skip_block")
    groups = {"encoder": names_under(model, "encoder"), "head": names_under(model, "head")}
    if is_query:
        groups.update({key: names_under(model, key) for key in ("projection", "spatial_position", "blocks")})
        groups["ball query"] = frozenset({"ball_query"})
    else:
        groups["decoder"] = names_under(model, "decoder") - unused
    return ParameterContract(all_names - unused, frozenset(), unused), (
        OptimizerContract("generator", all_names, groups),
    )


def _assert_batch(batch: Any) -> None:
    assert batch["rgb"].dtype == torch.uint8 and batch["rgb"].shape[:3] == (1, 32, 3)
    assert batch["position_valid"].dtype == batch["heatmap_valid"].dtype == torch.bool
    assert not (batch["position_valid"] & ~batch["heatmap_valid"]).any()


def _assert_prediction(output: Any) -> None:
    assert output.shape[:2] == (1, 32)
    assert output.dtype == torch.float32 and torch.isfinite(output).all()


def _restore(config: DictConfig, path: Path) -> Any:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return restore_temporal_model(saved["model_artifact"])


def _fit(*args: Any, **kwargs: Any) -> Any:
    from tests.integration.tasks.ball_detection.contract_loops import fit_loop

    return fit_loop(*args, **kwargs)


def _save(source: Path, target: Path) -> None:
    target.write_bytes(source.read_bytes())


def _public_prediction(model: Any, batch: Any) -> Any:
    raw = _prediction(model, batch)
    if isinstance(model, DeepMDDQueryDetector):
        return raw
    return dict(raw=raw, decoded=MDDHeatmapAdapter(model.config).decode_output(raw))


def family(selector: str) -> ModelFamily:
    return ModelFamily(
        name=selector,
        compose=lambda root, gan: _compose(root, gan, selector),
        build=_build,
        batch=_batch,
        supervised_result=_result,
        predict=_public_prediction,
        save=_save,
        restore=_restore,
        parameters=parameter_contract,
        assert_batch=_assert_batch,
        assert_prediction=_assert_prediction,
        fit=_fit,
    )


FAMILIES = {
    "conv_next_unet": CONVNEXT,
    **{selector: family(selector) for selector in TEMPORAL_ARCHITECTURES},
}
