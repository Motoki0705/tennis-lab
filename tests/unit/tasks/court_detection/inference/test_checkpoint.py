"""Inference-only parsing and strict loading without a Lightning training run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from omegaconf import OmegaConf

from src.tasks.court_detection.configuration import (
    CourtTrainingConfig,
)
from src.tasks.court_detection.data.bundle_state import serialize_target_bundle
from src.tasks.court_detection.data.processing.geometry import CourtProcessingGeometry
from src.tasks.court_detection.inference.checkpoint import (
    CourtInferenceSpec,
)
from src.tasks.court_detection.model_io import factory
from src.tasks.court_detection.model_io.contracts import (
    CourtModelIOError,
    CourtModelSpec,
)
from src.tasks.court_detection.model_io.images import prepare_court_input
from src.utils.configuration import (
    PathContractError,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from tests.unit.tasks.court_detection.inference.test_pose_output_predictors import (
    _bundle,
)
from tests.unit.tasks.court_detection.test_configuration import _compose


def test_inference_does_not_fabricate_unused_training_configuration() -> None:
    config = OmegaConf.to_container(_compose("synthetic_court"), resolve=True)
    assert isinstance(config, dict)
    config.pop("run")
    before = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
    spec = CourtInferenceSpec.from_checkpoint_config(
        config, serialize_target_bundle(_bundle())
    )
    assert spec.target_bundle.kinds == ("kp", "seg", "line")
    assert spec.short_side > 0
    assert config == before
    with pytest.raises(Exception, match="run"):
        CourtTrainingConfig.from_config(config)


def test_saved_encoder_assets_separate_checkpoint_and_external_source_roots(
    tmp_path: Path,
) -> None:
    config = OmegaConf.to_container(
        _compose("synthetic_court", f"paths.project_root={tmp_path}"),
        resolve=True,
    )
    assert isinstance(config, dict)
    resolver = PathResolver(
        RuntimePathRoots.from_mapping(config["paths"], repository_root=tmp_path)
    )
    spec = CourtInferenceSpec.from_checkpoint_config(
        config, serialize_target_bundle(_bundle()), resolver=resolver
    )
    repository, weights = spec.model.encoder.repository_path, spec.model.encoder.checkpoint_path
    assert repository is not None and weights is not None
    assert resolver.validate(PathRole.EXTERNAL_ASSET, repository) == repository
    assert resolver.validate(PathRole.CHECKPOINT, weights) == weights
    assert spec.model.encoder.repository_path == tmp_path / "third_party/dinov3"
    assert spec.backbone_asset_migration is None


@pytest.mark.parametrize('omegaconf_input', [False, True])
def test_legacy_saved_asset_layout_is_explicit_and_does_not_mutate_metadata(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, omegaconf_input: bool,
) -> None:
    config = OmegaConf.to_container(_compose('synthetic_court', f'paths.project_root={tmp_path}',
        'paths.checkpoint_root=outputs'), resolve=True)
    assert isinstance(config, dict)
    model = config['model']
    assert isinstance(model, dict)
    encoder = model['encoder']
    assert isinstance(encoder, dict)
    filename = Path(str(encoder['checkpoint_path'])).name
    encoder['checkpoint_path'] = f'dinov3/checkpoints/{filename}'
    before = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
    saved = OmegaConf.create(config) if omegaconf_input else config
    spec = CourtInferenceSpec.from_checkpoint_config(saved, serialize_target_bundle(_bundle()))
    assert spec.model.encoder.checkpoint_path == tmp_path / 'ckpt/dinov3' / filename
    assert spec.architecture['encoder']['checkpoint_path'] == encoder['checkpoint_path']
    assert spec.backbone_asset_migration == {
        'layout': 'external_dinov3_to_checkpoint',
        'saved_path': f'dinov3/checkpoints/{filename}',
        'runtime_path': f'dinov3/{filename}',
        'checkpoint_root': str(tmp_path / 'ckpt'),
    }
    assert 'Migrating saved DINOv3 asset path' in caplog.text
    assert config == before
    assert OmegaConf.to_container(OmegaConf.create(saved), resolve=True) == before


@pytest.mark.parametrize('saved_path', [
    'dinov3/checkpoints', 'dinov3/checkpoints/', 'dinov3/checkpoints/../unexpected.pth',
    'dinov3/checkpoints/.', 'dinov3/checkpoints/..', 'dinov3/checkpoints/nested/model.pth',
    'dinov3/checkpoints/model\\outside.pth', 'dinov3/checkpoints/ model.pth',
    'dinov3/checkpoints/model.pth ', 'dinov3/checkpoints/model\x00.pth',
])
def test_legacy_asset_layout_requires_exactly_one_filename(saved_path: str) -> None:
    config = _compose('synthetic_court')
    config.model.encoder.checkpoint_path = saved_path
    with pytest.raises(CourtModelIOError, match='exactly one checkpoint'):
        CourtInferenceSpec.from_checkpoint_config(config, serialize_target_bundle(_bundle()))


def test_migrated_asset_is_resolved_only_within_the_runtime_checkpoint_root(tmp_path: Path) -> None:
    config = _compose('synthetic_court', f'paths.project_root={tmp_path}')
    config.model.encoder.checkpoint_path = 'dinov3/checkpoints/model.pth'
    checkpoint_root = tmp_path / 'ckpt'
    checkpoint_root.mkdir()
    foreign_root = tmp_path / 'foreign'
    foreign_root.mkdir()
    (foreign_root / 'model.pth').write_bytes(b'outside the declared checkpoint authority')
    (checkpoint_root / 'dinov3').symlink_to(foreign_root, target_is_directory=True)
    original = OmegaConf.to_container(config, resolve=True)
    with pytest.raises(PathContractError, match='parent outside its root'):
        CourtInferenceSpec.from_checkpoint_config(config, serialize_target_bundle(_bundle()))
    assert OmegaConf.to_container(config, resolve=True) == original


def test_pose_inference_keeps_saved_resize_and_padding_contract() -> None:
    config = _compose(
        "synthetic_court",
        "loss.pose.enabled=true",
        "loss.pose.translation_weight=1.0",
        "loss.pose.rotation_weight=1.0",
        "loss.pose.focal_weight=1.0",
        "data.augmentation.preserve_fx_fy=true",
        "data.augmentation.patch_size=32",
    )
    spec = CourtInferenceSpec.from_checkpoint_config(
        config, serialize_target_bundle(_bundle())
    )
    assert spec.pose_long_side is True
    assert spec.patch_size == 32
    assert spec.short_side == config.data.augmentation.val_short_side


@pytest.mark.parametrize("width,height", [(1920, 1080), (1080, 1920), (848, 361)])
def test_dense_only_checkpoint_and_training_share_long_side_geometry(
    monkeypatch: pytest.MonkeyPatch, width: int, height: int,
) -> None:
    config = _compose(
        "synthetic_court", "data/augmentation=pose_safe",
        "data.augmentation.train_scales=[512]", "data.augmentation.val_short_side=512",
    )
    runtime = CourtTrainingConfig.from_config(config)
    assert not runtime.loss.pose.enabled
    spec = CourtInferenceSpec.from_checkpoint_config(config, serialize_target_bundle(_bundle()))
    captured: dict[str, Any] = {}
    monkeypatch.setattr(factory, "build_court_inference_pair", lambda **kwargs: captured.update(kwargs))
    factory.build_court_detection_pair(config, target_bundle=_bundle())
    assert captured["pose_long_side"] == spec.pose_long_side is True
    assert captured["short_side"] == spec.short_side == 512
    assert captured["patch_size"] == spec.patch_size
    image: NDArray[np.uint8] = np.zeros((height, width, 3), dtype=np.uint8)
    model_spec = CourtModelSpec(_bundle(), 3, spec.short_side,
                               pose_long_side=spec.pose_long_side, patch_size=spec.patch_size)
    prepared = prepare_court_input(image, spec=model_spec, device=torch.device("cpu"))
    for is_train in (True, False):
        plan = CourtProcessingGeometry(runtime.data.augmentation, is_train=is_train,
                                       require_pose=False)._sample_once((width, height))
        assert prepared.images.shape[-2:] == plan.output_size_hw
        assert prepared.content_size_hw == plan.content_size_hw
        assert prepared.source_from_model.scale_xy == pytest.approx((max(width, height) / 512,) * 2)
        assert prepared.source_from_model.offset_xy == (0, 0)
