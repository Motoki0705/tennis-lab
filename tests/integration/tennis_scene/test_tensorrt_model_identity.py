"""Connect verified TensorRT assets to the standard scene declarations."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.recipes.assets import (
    enabled_model_assets,
    standard_model_components,
)
from src.tennis_scene.pipeline.runtime.model_resources import (
    clip_tensorrt,
    dino_tensorrt,
    gvhmr_tensorrt,
    hmr2_tensorrt,
    rfdetr_tensorrt,
    rtmpose_tensorrt,
    vitpose_tensorrt,
)
from src.tennis_scene.pipeline.runtime.tensorrt_assets import TensorRTModel
from src.utils.models.tensorrt_artifacts import (
    ENGINE_MANIFEST,
    EXPORT_MANIFEST,
    ONNX_FILE,
    PLAN_FILE,
    EngineEnvironment,
    EngineManifest,
    ExportManifest,
    InputProfile,
)
from src.utils.models.tensorrt_runtime import TensorRTRunner
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
    materialize_assets,
    runtime,
)


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _make_bundle(
    model: TensorRTModel, root: Path, environment: EngineEnvironment, *, max_batch: int = 4,
) -> None:
    root.mkdir(parents=True)
    (root / ONNX_FILE).write_bytes(b"test export")
    (root / PLAN_FILE).write_bytes(b"test plan")
    export = ExportManifest(
        model=model.model,
        settings=model.settings,
        sources={name: _hash(path) for name, path in model.assets.items()},
        onnx_files={ONNX_FILE: _hash(root / ONNX_FILE)},
        inputs=model.inputs,
        outputs=model.outputs,
    )
    (root / EXPORT_MANIFEST).write_text(export.model_dump_json())
    profiles = {}
    for name, tensor in model.inputs.items():
        shapes = tuple(
            tuple(
                dim
                if dim != -1
                else batch * model.batch_multiplier
                if i == 0
                else frames
                for i, dim in enumerate(tensor.shape)
            )
            for batch, frames in ((1, 2), (2, 145), (max_batch, 177))
        )
        profiles[name] = InputProfile(
            minimum=shapes[0], optimum=shapes[1], maximum=shapes[2]
        )
    engine = EngineManifest(
        export_sha256=_hash(root / EXPORT_MANIFEST),
        plan_sha256=_hash(root / PLAN_FILE),
        environment=environment,
        profiles=profiles,
    )
    (root / ENGINE_MANIFEST).write_text(engine.model_dump_json())


def test_all_tensorrt_model_declarations_reach_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    overrides = ("device=cuda", "gvhmr.enabled=true")
    base = runtime(tmp_path, overrides=overrides)
    materialize_assets(
        enabled_model_assets(base).values(), tmp_path, court=base.court_kp
    )
    fp32 = TennisSceneOrchestrator(base).publication_identity()
    people = base.people
    environment = EngineEnvironment(
        tensorrt_version="10.14.1", device_name="test GPU", compute_capability=(12, 0)
    )
    monkeypatch.setattr(
        "src.tennis_scene.pipeline.runtime.tensorrt_assets.resolve_device", torch.device
    )
    monkeypatch.setattr(
        "src.tennis_scene.pipeline.runtime.tensorrt_assets.tensorrt_module", object
    )
    monkeypatch.setattr(
        "src.tennis_scene.pipeline.runtime.tensorrt_assets.engine_environment",
        lambda *_: environment,
    )
    models = {
        "dino_detector": (
            "person_detection",
            "detector",
            dino_tensorrt(people, 750, 1333),
            2,
        ),
        "vitpose": ("person_pose_features", "pose", vitpose_tensorrt(people), 2),
        "clip_reid": (
            "person_appearance_features",
            "encoder",
            clip_tensorrt(base.tracking_encoder_weights),
            2,
        ),
        "hmr2": ("hmr2_features", "features", hmr2_tensorrt(people), 2),
        "gvhmr": ("gvhmr", "mesh", gvhmr_tensorrt(people), 4),
    }
    config_overrides = list(overrides)
    for name, (_, _, model, batch) in models.items():
        relative = f"tensorrt/{name}"
        _make_bundle(model, base.roots.checkpoint_root / relative, environment)
        prefix = f"people_models.runtime.{name}"
        config_overrides.extend(
            [
                f"{prefix}.backend=tensorrt",
                f"{prefix}.precision=fp16",
                f"{prefix}.engines=[{relative}]",
                f"{prefix}.batch_size={batch}",
            ]
        )
    cfg = runtime(tmp_path, overrides=tuple(config_overrides))
    configured = TennisSceneOrchestrator(cfg).publication_identity()
    components = standard_model_components(cfg, ())
    for _, (stage, alias, _, batch) in models.items():
        declaration = components[stage].model_specs()[alias]
        entry: dict[str, Any] = configured["models"][stage][alias]
        assert declaration.dtype == entry["dtype"] == "float16"
        assert declaration.settings == entry["settings"]
        assert entry["settings"]["backend"] == "tensorrt"
        assert entry["settings"]["precision"] == "fp16"
        assert entry["settings"]["batch_size"] == batch
        assert (
            entry["assets"]["engine_0/engine.plan"]["sha256"]
            == sha256(b"test plan").hexdigest()
        )
        assert fp32["models"][stage][alias]["dtype"] == "float32"
        assert "engine_0/engine.plan" not in fp32["models"][stage][alias]["assets"]
    gvhmr_export = base.roots.checkpoint_root / "tensorrt/gvhmr" / EXPORT_MANIFEST
    export = ExportManifest.model_validate_json(gvhmr_export.read_bytes())
    assert export.settings["attention_mask"] == "additive-finite"
    too_large = runtime(tmp_path, overrides=(*config_overrides, "people_models.runtime.gvhmr.batch_size=5"))
    with pytest.raises(ValueError, match="outside profile"):
        standard_model_components(too_large, ())["gvhmr"].model_specs()

    # Four logical crops require eight engine images because flip is enabled.
    pose_batch = "people_models.runtime.vitpose.batch_size="
    config_overrides = [
        value for value in config_overrides if not value.startswith(pose_batch)
    ]
    too_large = runtime(tmp_path, overrides=(*config_overrides, f"{pose_batch}5"))
    with pytest.raises(ValueError, match=r"\(10, 3, 256, 192\) outside profile"):
        TennisSceneOrchestrator(too_large).publication_identity()


def test_people_engine_profiles_and_plan_bytes_bind_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = (
        "device=cuda", "people_models.detector=rfdetr-l", "people_models.pose=rtmpose-x",
        "people_models.runtime.rfdetr_l.precision=fp16", "people_models.runtime.rfdetr_l.backend=tensorrt",
        "people_models.runtime.rfdetr_l.batch_size=2", "people_models.runtime.rfdetr_l.engines=[rf/1,rf/2]",
        "people_models.runtime.rtmpose_x.precision=fp16", "people_models.runtime.rtmpose_x.backend=tensorrt",
        "people_models.runtime.rtmpose_x.batch_size=4", "people_models.runtime.rtmpose_x.engines=[pose]",
    )
    cfg = runtime(tmp_path, overrides=overrides)
    materialize_assets(enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.model_resources.require_people_checkpoint", lambda *_: None)
    environment = EngineEnvironment(tensorrt_version="10.14.1", device_name="test GPU", compute_capability=(12, 0))
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.tensorrt_assets.resolve_device", torch.device)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.tensorrt_assets.tensorrt_module", object)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.tensorrt_assets.engine_environment", lambda *_: environment)
    with pytest.raises(FileNotFoundError, match=r"engine\.json.*tensorrt prepare"):
        TennisSceneOrchestrator(cfg).publication_identity()
    _make_bundle(rtmpose_tensorrt(cfg.people), cfg.roots.checkpoint_root / "pose", environment)
    with pytest.raises(FileNotFoundError, match=r"export\.json.*tensorrt prepare"):
        TennisSceneOrchestrator(cfg).publication_identity()
    for batch in (1, 2):
        _make_bundle(rfdetr_tensorrt(cfg.people, batch), cfg.roots.checkpoint_root / f"rf/{batch}", environment)
    identity = TennisSceneOrchestrator(cfg).publication_identity()
    assert identity["people_models"] == {"detector": "rfdetr-l", "pose": "rtmpose-x"}
    detection = identity["models"]["person_detection"]["detector"]
    pose = identity["models"]["person_pose_features"]["pose"]
    assert detection["settings"]["runtime"]["confidence"] == .30
    assert detection["settings"]["engines"][1]["profiles"]["input"]["minimum"] == [2, 3, 704, 704]
    assert pose["settings"]["joint_confidence"] == "raw_simcc_peak"
    assert pose["settings"]["engines"][0]["profiles"]["pixels"]["maximum"] == [4, 3, 384, 288]
    with pytest.raises(ValueError, match="outside profile"):
        TennisSceneOrchestrator(runtime(tmp_path, overrides=(*overrides, "people_models.runtime.rtmpose_x.batch_size=5"))).publication_identity()
    (cfg.roots.checkpoint_root / "rf/2" / PLAN_FILE).write_bytes(b"wrong engine")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        TennisSceneOrchestrator(cfg).publication_identity()


@pytest.mark.parametrize(
    "difference", [
        {"device_name": "another GPU", "compute_capability": (8, 0)},
        {"tensorrt_version": "10.14.2"},
    ],
)
def test_incompatible_engine_identifies_bundle_and_preparation_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, difference: dict[str, object],
) -> None:
    cfg = runtime(tmp_path, overrides=("device=cuda",))
    spec = hmr2_tensorrt(cfg.people)
    materialize_assets(spec.assets.values(), tmp_path)
    bundle = cfg.roots.checkpoint_root / "hmr2/bundle"
    environment = EngineEnvironment(tensorrt_version="10.14.1", device_name="test GPU", compute_capability=(12, 0))
    _make_bundle(spec, bundle, environment)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.tensorrt_assets.resolve_device", torch.device)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.tensorrt_assets.tensorrt_module", object)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.tensorrt_assets.engine_environment",
                        lambda *_: environment.model_copy(update=difference))
    declared = spec.bind(bundle, device="cuda", batch_size=1)
    monkeypatch.setattr("src.utils.models.tensorrt_runtime.tensorrt_module", object)
    monkeypatch.setattr("src.utils.models.tensorrt_runtime.engine_environment",
                        lambda *_: environment.model_copy(update=difference))
    with pytest.raises(ValueError, match="environment mismatch.*rebuild") as error:
        TensorRTRunner(declared, torch.device("cuda"))
    assert str(bundle) in str(error.value)
    with pytest.raises(ValueError, match="environment mismatch.*tensorrt prepare"):
        spec.bind(bundle, device="cuda", batch_size=1, require_environment=True)
