"""Check the documented model export CLI before model loading or ONNX work."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from src.submodules.people_model_assets import PEOPLE_MODEL_CHECKPOINTS
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.runtime.tensorrt_assets import TensorRTModel
from src.tennis_scene.scripts import tensorrt
from src.utils.models.tensorrt_artifacts import (
    EXPORT_MANIFEST,
    ExportManifest,
    TensorSpec,
)


@pytest.mark.parametrize("options", [
    [], ["--override=~event_detection", "--override=~execution.event_detection"],
], ids=["default", "absent"])
def test_export_cli_reaches_model_dispatch_without_an_event_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str],
) -> None:
    bundle = tmp_path / "bundle"
    seen = []

    def export_model(directory: Path, config: PipelineRuntimeConfig, model: str, *_args: object, **_kwargs: object) -> None:
        assert config.people.vitpose_checkpoint.name == "vitpose-h-multi-coco.pth"
        assert config.event_detection is None
        seen.append((model, directory))

    monkeypatch.setattr(sys, "argv", [
        "tensorrt", "export", "vitpose", str(bundle),
        f"--override=paths.checkpoint_root={tmp_path / 'ckpt'}", *options,
    ])
    monkeypatch.setattr(tensorrt.torch.backends.mha, "set_fastpath_enabled", lambda _: None)
    monkeypatch.setattr(tensorrt, "_export_model", export_model)
    tensorrt.main()
    assert seen == [("vitpose", bundle)]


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


def test_prepare_selects_a_gvhmr_profile_covering_the_standard_clip_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tensorrt._pipeline([f"paths.checkpoint_root={tmp_path / 'ckpt'}"])
    preparations = []

    def prepare(directory: Path, _config: PipelineRuntimeConfig, model: str, _spec: TensorRTModel, **kwargs: object) -> None:
        preparations.append((model, directory, kwargs["batch"], kwargs["frames"]))

    monkeypatch.setattr(tensorrt, "_prepare_bundle", prepare)
    monkeypatch.setattr(tensorrt, "tensorrt_module", object)
    monkeypatch.setattr(tensorrt, "engine_environment", lambda *_: "fixture")
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.model_resources.require_people_checkpoint", lambda *_: None)
    tensorrt._prepare_defaults(config, torch.device("cuda:0"))
    assert preparations[-1] == (
        "gvhmr", config.roots.checkpoint_root / "tensorrt/gvhmr/l2-177-2048/b1-4",
        4, (2, 177, 2048),
    )
    assert config.sampling_max_frames == 2048


@pytest.mark.parametrize("model", ["rfdetr-l", "rtmpose-x"])
def test_missing_standard_weight_reports_the_official_source_and_rebuild_command(
    tmp_path: Path, model: str,
) -> None:
    config = tensorrt._pipeline([f"paths.checkpoint_root={tmp_path}"])
    with pytest.raises(FileNotFoundError) as missing:
        tensorrt._model_spec(config, model)
    message = str(missing.value)
    pin = PEOPLE_MODEL_CHECKPOINTS[model]
    assert str(tmp_path / pin.relative_path) in message
    assert pin.source_url in message
    assert "src.tennis_scene.scripts.tensorrt prepare" in message
