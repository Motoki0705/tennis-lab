from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.tennis_scene.pipeline.runtime.tensorrt_assets import TensorRTModel
from src.tennis_scene.scripts import tensorrt
from src.utils.models.tensorrt_artifacts import (
    EXPORT_MANIFEST,
    ExportManifest,
    TensorSpec,
)


def test_bundle_preparation_publishes_only_after_validation_and_reuses_verified_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = tensorrt._pipeline([f"paths.checkpoint_root={tmp_path / 'ckpt'}"])
    root = tmp_path / "model/b1"
    binding = TensorSpec(dtype="float16", shape=(-1, 3, 384, 288))
    manifest = ExportManifest(model="rtmpose-x", settings={}, sources={"weight": "a" * 64},
                              onnx_files={"model.onnx": "b" * 64}, inputs={"pixels": binding},
                              outputs={"pose": binding})
    built = []

    def export(directory: Path, *_args: object) -> None:
        directory.mkdir()
        (directory / EXPORT_MANIFEST).write_text(manifest.model_dump_json())
        built.append(directory)

    invalid = True

    def load(bundle: Path, _device: torch.device) -> None:
        assert (bundle / EXPORT_MANIFEST).is_file()
        if invalid:
            raise ValueError("cannot load plan")

    monkeypatch.setattr(tensorrt, "_export_model", export)
    monkeypatch.setattr(tensorrt, "build_bundle", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tensorrt, "TensorRTRunner", load)
    monkeypatch.setattr(TensorRTModel, "bind", lambda _self, directory, **_kwargs: directory)
    model = TensorRTModel("rtmpose-x", {}, {}, {"pixels": binding}, {"pose": binding})

    def prepare() -> None:
        tensorrt._prepare_bundle(root, cfg, "rtmpose-x", model, device=torch.device("cuda:0"),
                                 batch=8, workspace_mib=1536, frames=None)

    with pytest.raises(ValueError, match="cannot load plan"):
        prepare()
    assert not root.exists() and not built[0].exists()
    invalid = False
    prepare()
    assert (root / EXPORT_MANIFEST).is_file()
    prepare()
    assert len(built) == 2
