"""Installation must report all faults without selecting substitutes or using CUDA."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.submodules.models.fasthmr.assets import CHECKPOINT_SHA256
from src.tennis_scene import preflight
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.installation_assets import (
    INSTALLATION_ASSETS,
    LEGACY_PEOPLE_ASSETS,
)
from src.tennis_scene.pipeline.recipes.assets import enabled_model_assets
from src.tennis_scene.preflight import (
    AssetRequirement,
    check_assets,
    standard_requirements,
)
from src.utils.checksum import FileIntegrityError
from src.utils.configuration import PathContractError
from src.utils.paths import PROJECT_ROOT


def _installation_config(tmp_path: Path, *overrides: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "src/tennis_scene/configs"), version_base="1.3"):
        return compose(config_name="pipeline", overrides=[f"paths.checkpoint_root={tmp_path / 'ckpt'}",
            f"paths.data_root={tmp_path / 'data'}", f"paths.external_asset_root={tmp_path / 'third_party'}",
            "event_detection.method=rule", *overrides])


@pytest.fixture
def installation_config(tmp_path: Path) -> DictConfig:
    return _installation_config(tmp_path)


def test_reports_missing_corrupt_and_extension_faults_together(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.pth"
    corrupt.write_bytes(b"wrong checkpoint")

    def incompatible_extension() -> Path:
        raise RuntimeError("PyTorch binary mismatch")

    result = check_assets([
        AssetRequirement("court", tmp_path / "court.ckpt", "0" * 64),
        AssetRequirement("ball", tmp_path / "ball.ckpt", "1" * 64),
        AssetRequirement("encoder", corrupt, "2" * 64),
    ], extension_validator=incompatible_extension)
    assert [(check.name, check.status) for check in result] == [
        ("court", "missing"), ("ball", "missing"), ("encoder", "mismatch"), ("dino_extension", "error")]
    assert result[2].sha256 == hashlib.sha256(corrupt.read_bytes()).hexdigest()
    assert "PyTorch binary mismatch" in result[-1].detail
    assert not (tmp_path / "court.ckpt").exists()


def test_hash_integrity_failure_does_not_hide_other_missing_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    present = tmp_path / "present.pth"
    present.touch()

    def fail(path: Path) -> str:
        raise FileIntegrityError("file changed during read", details={"path": str(path)})

    monkeypatch.setattr(preflight, "dual_sha256", fail)
    result = check_assets([AssetRequirement("unreadable", present, "0" * 64), AssetRequirement("missing", tmp_path / "absent")],
                          extension_validator=lambda: tmp_path / "extension.so")
    assert [check.status for check in result] == ["error", "missing", "ok"]
    assert "file changed" in result[0].detail


def test_shared_checkpoint_is_hashed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared = tmp_path / "encoder.pth"
    shared.write_bytes(b"encoder")
    digest = hashlib.sha256(b"encoder").hexdigest()
    calls = []

    def hash_file(path: Path) -> str:
        calls.append(path)
        return digest

    monkeypatch.setattr(preflight, "dual_sha256", hash_file)
    result = check_assets([AssetRequirement("tracking", shared, digest), AssetRequirement("association", shared, digest)],
                          extension_validator=lambda: tmp_path / "extension.so")
    assert all(check.status == "ok" for check in result)
    assert calls == [shared]


@pytest.mark.parametrize("name", ["vitpose", "hmr2"])
@pytest.mark.parametrize("fault", ["same_size", "truncated", "quota_html", "lfs_pointer"])
def test_acquired_gvhmr_weights_keep_byte_pins_in_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, fault: str,
) -> None:
    config = _installation_config(tmp_path, "people_models.pose=vitpose-h")
    valid = b"known acquired checkpoint bytes"
    digest = hashlib.sha256(valid).hexdigest()
    # Keep this CPU regression small; real release pins are checked separately
    # with acquired files, rather than manufacturing multi-GB test weights.
    catalog = "LEGACY_PEOPLE_ASSETS" if name == "vitpose" else "INSTALLATION_ASSETS"
    assets = LEGACY_PEOPLE_ASSETS if name == "vitpose" else INSTALLATION_ASSETS
    monkeypatch.setattr(preflight, catalog, tuple(
        replace(asset, sha256=digest, size_bytes=len(valid)) if asset.name == name else asset
        for asset in assets))
    requirement = next(item for item in preflight.configured_requirements(config) if item.name == name)
    requirement.path.parent.mkdir(parents=True)
    requirement.path.write_bytes(valid)
    assert requirement.sha256 == digest
    assert requirement.size_bytes == len(valid)

    def extension() -> Path:
        return Path(requirement.path).parent / "unused-extension.so"

    accepted = check_assets([requirement], extension_validator=extension)
    assert all(check.status == "ok" for check in accepted)
    assert accepted[0].sha256 == digest

    corrupt = {
        "same_size": b"X" + valid[1:],
        "truncated": valid[:-1],
        "quota_html": b"<html><title>Google Drive - Quota exceeded</title></html>",
        "lfs_pointer": f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(valid)}\n".encode(),
    }[fault]
    requirement.path.write_bytes(corrupt)
    rejected = check_assets([requirement], extension_validator=extension)
    assert rejected[0].status == "mismatch"
    if fault == "same_size":
        assert rejected[0].sha256 == hashlib.sha256(corrupt).hexdigest()
    else:
        assert f"Expected {len(valid)} bytes, got {len(corrupt)}" == rejected[0].detail
    assert requirement.path.read_bytes() == corrupt


def test_standard_inventory_covers_recipe_source_sample_and_visualization(tmp_path: Path) -> None:
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "src/tennis_scene/configs"), version_base="1.3"):
        config = compose(config_name="pipeline", overrides=[f"paths.checkpoint_root={tmp_path / 'ckpt'}",
            f"paths.data_root={tmp_path / 'data'}", f"paths.external_asset_root={tmp_path / 'third_party'}",
            "event_detection.method=rule"])
    runtime = PipelineRuntimeConfig.from_config(config)
    requirements = standard_requirements(runtime)
    paths = {item.path for item in requirements}
    assert set(enabled_model_assets(runtime).values()) <= paths
    assert {tmp_path / "ckpt" / asset.filename for asset in INSTALLATION_ASSETS} <= paths
    names = {item.name for item in requirements}
    assert {"rfdetr-l", "rtmpose-x", "dinov3_hub", "dinov3_backbones",
            "sample_clip.json", "sample_LICENSE", "video_cam0", "video_cam1", "video_cam2"} <= names
    assert {"dino_models", "dino_util", "dino_ops", "detector", "vitpose"}.isdisjoint(names)
    assert all(item.engine_file or item.sha256 is not None for item in requirements
               if item.path.is_relative_to(tmp_path / "ckpt"))
    assert {item.name for item in requirements if item.engine_file and item.path.name == "engine.plan"} == {
        f"{name}_engine_0/engine.plan" for name in ("rfdetr-l", "rtmpose-x", "hmr2", "clip_reid", "gvhmr")
    }
    missing = check_assets([item for item in requirements if item.engine_file], check_dino_extension=False)
    assert all(check.status == "missing" and "tensorrt prepare" in check.detail for check in missing)
    pins = {asset.name: asset for asset in INSTALLATION_ASSETS}
    for name in ("rfdetr-l", "rtmpose-x", "hmr2"):
        requirement = next(item for item in requirements if item.name == name)
        assert requirement.sha256 == pins[name].sha256
        assert requirement.size_bytes == pins[name].size_bytes
    assert pins["hmr2"].size_bytes is not None


@pytest.mark.parametrize("profile", ["standard", "no_body", "no_people", "annotation"])
def test_diagnostic_inventory_matches_typed_runtime(installation_config: DictConfig, profile: str) -> None:
    if profile in {"no_body", "no_people"}:
        installation_config.gvhmr.enabled = False
    if profile == "no_people":
        installation_config.person_observations.enabled = False
        installation_config.player_reconstruction.enabled = False
    if profile == "annotation":
        installation_config.event_detection.method = "annotation"
        installation_config.event_detection.match_directory = "tennis_multiview/matches/match_001"
    runtime = PipelineRuntimeConfig.from_config(installation_config)
    diagnostic = preflight.configured_requirements(installation_config)
    assert {item.name: item for item in diagnostic} == {item.name: item for item in standard_requirements(runtime)}


def test_fasthmr_inventory_uses_native_assets(tmp_path: Path) -> None:
    installation_config = _installation_config(
        tmp_path, "recipe=fasthmr",
        "+fasthmr={repository:FastHMR,assets:fasthmr,backend:pt32,feature_batch_size:16,seed:0}",
    )
    runtime = PipelineRuntimeConfig.from_config(installation_config)
    requirements = {item.name: item for item in preflight.configured_requirements(installation_config)}
    assert requirements == {item.name: item for item in standard_requirements(runtime)}
    for asset in ("backbone", "fov", "mean_params", "smpl"):
        assert requirements[f"fasthmr_{asset}"].sha256 == CHECKPOINT_SHA256[asset]
    assert requirements["fasthmr_smpl"].path.name == "SMPL_NEUTRAL.pkl"
    assert not {"hmr2", "gvhmr", "body_model"} & requirements.keys()


def test_normalized_sample_spelling_keeps_byte_pins_and_companion_files(installation_config: DictConfig) -> None:
    installation_config.video_paths = ["samples/./cam0.mp4", "samples/sub/../cam1.mp4", "samples/cam2.mp4"]
    runtime = PipelineRuntimeConfig.from_config(installation_config)
    diagnostic = preflight.configured_requirements(installation_config)
    assert {item.name: item for item in diagnostic} == {item.name: item for item in standard_requirements(runtime)}
    sample = [item for item in diagnostic if item.name.startswith(("video_", "sample_"))]
    assert len(sample) == 5
    assert all(item.sha256 is not None for item in sample)


def test_ecpose_inventory_selects_the_pinned_model_and_explicit_engine(tmp_path: Path) -> None:
    installation_config = _installation_config(
        tmp_path, "recipe=ecpose",
        "+ecpose={repository:EdgeCrafter,checkpoint:ecpose/x.pth,model:ecpose-x-o365,"
        "backend:trt16,engine:ecpose/x-engine,batch_size:2,confidence:0.3,box_margin:0.1}",
    )
    runtime = PipelineRuntimeConfig.from_config(installation_config)
    assert runtime.ecpose is not None
    requirements = {item.name: item for item in preflight.configured_requirements(installation_config)}
    assert requirements == {item.name: item for item in standard_requirements(runtime)}
    assert requirements["ecpose"].sha256 == runtime.ecpose.release.sha256
    assert requirements["ecpose_engine.plan"].path.name == "engine.plan"
    assert requirements["ecpose_model_config"].path.name == "ecpose_x_coco.yml"
    assert not {"detector", "vitpose", "dino_models", "dino_ops"} & requirements.keys()
    assert {"hmr2", "gvhmr", "tracking_encoder", "aflink"} <= requirements.keys()


@pytest.mark.parametrize(("detector", "pose", "expected", "absent"), [
    ("dino", "rtmpose-x", {"detector", "dino_ops", "rtmpose-x", "rtmpose-x_engine_0/engine.plan"}, {"vitpose", "rfdetr-l"}),
    ("rfdetr-l", "vitpose-h", {"rfdetr-l", "vitpose"}, {"detector", "dino_ops", "rtmpose-x"}),
    ("rfdetr-l", "rtmpose-x", {"rfdetr-l", "rtmpose-x", "rtmpose-x_engine_0/engine.plan"}, {"detector", "dino_ops", "vitpose"}),
])
def test_people_inventory_matches_configured_mixed_models(
    installation_config: DictConfig, detector: str, pose: str, expected: set[str], absent: set[str],
) -> None:
    installation_config.people_models.detector = detector
    installation_config.people_models.pose = pose
    runtime_pose = installation_config.people_models.runtime.rtmpose_x
    runtime_pose.backend, runtime_pose.precision, runtime_pose.engines = "tensorrt", "fp16", ["tensorrt/pose"]
    cfg = PipelineRuntimeConfig.from_config(installation_config)
    requirements = {item.name: item for item in preflight.configured_requirements(installation_config)}
    assert requirements == {item.name: item for item in standard_requirements(cfg)}
    assert expected <= requirements.keys() and not absent & requirements.keys()
    for model in {"rfdetr-l", "rtmpose-x"} & requirements.keys():
        assert requirements[model].sha256


def test_unreadable_association_recipe_does_not_hide_independent_assets(
    installation_config: DictConfig, tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    installation_config.paths.project_root = str(project)
    association = project / "src/tasks/player_association/configs/association_i964_r14_lovo_a.yaml"
    association.parent.mkdir(parents=True)
    association.write_text("appearance: [invalid YAML")
    checks = check_assets(preflight.configured_requirements(installation_config),
                          extension_validator=lambda: tmp_path / "extension.so")
    selected = {check.name: check for check in checks}
    assert selected["association_configuration"].status == "error"
    assert selected["association_configuration"].path == str(association)
    assert "Association encoder inventory unavailable" in selected["association_configuration"].detail
    assert "association_encoder" not in selected
    assert selected["court"].status == "missing"
    assert selected["ball"].status == "missing"
    assert selected["video_cam0"].status == "missing"


@pytest.mark.parametrize("asset", ["court", "vitpose", "tracking_encoder", "body_model", "dino_models", "video_cam0"])
def test_rejected_asset_is_not_inspected_and_other_failures_remain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asset: str,
) -> None:
    installation_config = _installation_config(tmp_path, "people_models.detector=dino", "people_models.pose=vitpose-h")
    entry = next(item.path for item in preflight.configured_requirements(installation_config) if item.name == asset)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"must not be read")
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.symlink_to(outside)

    original_is_file = Path.is_file
    original_open = Path.open
    original_hash = preflight.dual_sha256

    def guarded_is_file(path: Path) -> bool:
        assert path not in (entry, outside), "Rejected asset was inspected"
        return original_is_file(path)

    def guarded_open(path: Path, *args, **kwargs):
        assert path not in (entry, outside), "Rejected asset was opened"
        return original_open(path, *args, **kwargs)

    def guarded_hash(path: Path) -> str:
        assert path not in (entry, outside), "Rejected asset was hashed"
        actual: str = original_hash(path)
        return actual

    monkeypatch.setattr(Path, "is_file", guarded_is_file)
    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(preflight, "dual_sha256", guarded_hash)
    requirements = preflight.configured_requirements(installation_config)
    checks = check_assets(requirements, extension_validator=lambda: tmp_path / "extension.so")
    selected = {check.name: check for check in checks}
    assert selected[asset].status == "invalid_path"
    assert "escapes" in selected[asset].detail
    assert selected["ball"].status == "missing"
    assert selected["video_cam1"].status == "missing"
    assert selected["dino_extension"].status == "ok"
    if asset == "court":
        with pytest.raises(PathContractError, match="escapes"):
            PipelineRuntimeConfig.from_config(installation_config)
