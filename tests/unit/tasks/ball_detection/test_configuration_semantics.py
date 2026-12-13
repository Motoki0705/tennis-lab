"""Strict configuration for ball detection datasets."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from omegaconf.errors import InterpolationKeyError

from src.tasks.ball_detection.configuration import (
    BallRuntimePaths,
    validate_eval,
    validate_preview,
    validate_training,
    validate_visualization,
)
from src.tasks.ball_detection.data import build_ball_detection_datamodule
from src.tasks.ball_detection.evaluation.contracts import load_evaluation_manifest
from src.tasks.base.configuration import BaseRunConfig
from src.utils.configuration import ConfigurationError, PathRole
from src.utils.paths import PROJECT_ROOT


def _compose(
    tmp_path: Path, config_name: str, *, overrides: list[str] | None = None,
) -> DictConfig:
    config_dir = PROJECT_ROOT / "src/tasks/ball_detection/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        return compose(
            config_name=config_name,
            overrides=[f"paths.project_root={tmp_path}", *(overrides or [])],
        )


@pytest.mark.parametrize("config_name", ["train", "train_meiji_mixed"])
def test_training_defaults_to_three_datasets(tmp_path: Path, config_name: str) -> None:
    config = _compose(tmp_path, config_name)
    validate_training(config)
    assert config.data.teacher == "observed_only"
    assert [spec.name for spec in config.data.datasets] == ["tracknet", "meiji", "web"]
    assert list(config.data.datasets[1].recording_kinds) == ["3cam"]
    assert config.data.datasets[2].clip_limit == 1034


@pytest.mark.parametrize("source", ["store", "staged", "mixed_tracknet"])
def test_removed_sources_are_rejected_before_opening_data(tmp_path: Path, source: str) -> None:
    config = _compose(tmp_path, "train")
    with open_dict(config):
        config.data.source = source
    with pytest.raises(ConfigurationError, match="data.source"):
        validate_training(config)
    with pytest.raises(ConfigurationError, match="data.source"):
        build_ball_detection_datamodule(config)


@pytest.mark.parametrize("section, key", [("data", "t_max"), ("training", "staged")])
def test_variable_length_training_settings_are_rejected(tmp_path: Path, section: str, key: str) -> None:
    config = _compose(tmp_path, "train")
    with open_dict(config):
        config[section][key] = 8 if key == "t_max" else {}
    with pytest.raises(ConfigurationError):
        validate_training(config)


@pytest.mark.parametrize(
    "mutation", ["unknown_model", "missing_model", "wrong_type", "run_typo"]
)
def test_training_rejects_invalid_exact_configuration(tmp_path: Path, mutation: str) -> None:
    config = _compose(tmp_path, "train")
    with open_dict(config):
        if mutation == "unknown_model":
            config.model["num_frmaes"] = 8
        elif mutation == "missing_model":
            del config.model.num_frames
        elif mutation == "wrong_type":
            config.model.num_frames = "8"
        else:
            config.run["num_frmaes"] = 8

    with pytest.raises((ConfigurationError, InterpolationKeyError)):
        validate_training(config)


def test_eval_rejects_missing_required_field(tmp_path: Path) -> None:
    config = _compose(tmp_path, "eval")
    with open_dict(config):
        del config.evaluation.max_batches_per_split

    with pytest.raises(ConfigurationError):
        validate_eval(config)


def test_training_rejects_conflicting_checkpoint_inputs(tmp_path: Path) -> None:
    config = _compose(tmp_path, "train")
    config.run.resume = "resume.ckpt"
    config.run.init_weights = "init.ckpt"

    with pytest.raises(ConfigurationError):
        validate_training(config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("training.checkpoint.enabled", False),
        ("training.checkpoint.save_top_k", 1),
        ("training.checkpoint.filename", "best"),
        ("training.trainer.check_val_every_n_epoch", 2),
        ("training.validation_candidates.max_candidates", 1),
        ("training.validation_candidates.nms_kernel", 3),
        ("training.validation_candidates.patch_size", 3),
        ("training.validation_candidates.subpixel_refine", False),
        ("training.validation_candidates.radius_source_px", 4.0),
    ],
)
def test_training_rejects_policy_that_loses_epoch_candidates(
    tmp_path: Path, key: str, value: object,
) -> None:
    from src.tasks.ball_detection.training.convnext_heatmap.runner import (
        BallDetectionTrainingRunner,
    )

    config = _compose(tmp_path, "train")
    OmegaConf.update(config, key, value)
    with pytest.raises(ConfigurationError):
        validate_training(config)
    with pytest.raises(ConfigurationError):
        BallDetectionTrainingRunner().validate_runtime_config(config)


def test_training_does_not_default_missing_candidate_settings(tmp_path: Path) -> None:
    config = _compose(tmp_path, "train")
    with open_dict(config):
        del config.training.validation_candidates
    with pytest.raises(ConfigurationError, match="validation_candidates"):
        validate_training(config)


@pytest.mark.parametrize(
    ("name", "overrides"),
    [("train", []), ("train", ["training=gan"]),
     ("train_meiji_mixed", [])],
)
def test_all_training_profiles_keep_every_epoch_with_the_same_candidate_metric(
    tmp_path: Path, name: str, overrides: list[str],
) -> None:
    from src.tasks.ball_detection.configuration import validate_epoch_candidate_policy

    config = _compose(tmp_path, name, overrides=overrides)
    validate_epoch_candidate_policy(config)
    assert config.training.checkpoint.save_top_k == -1
    assert config.training.checkpoint.mode == "max"
    assert config.training.checkpoint.monitor == (
        "val/meiji/candidate_recall_at_8_20px" if name == "train_meiji_mixed" else "val/candidate_recall_at_8_20px"
    )


def test_derived_output_rejects_parent_escape(tmp_path: Path) -> None:
    paths = BallRuntimePaths.from_config(_compose(tmp_path, "train"))

    with pytest.raises(ConfigurationError):
        paths.output("../escape")


def test_visualization_rejects_absolute_clip_path(tmp_path: Path) -> None:
    config = _compose(tmp_path, "visualize")
    config.visualization.dataset_dir = "/tmp/clip"

    with pytest.raises(ConfigurationError):
        validate_visualization(config)


@pytest.mark.parametrize("initialize_from_run", [False, True])
def test_training_resolves_initial_weights_from_declared_root(
    tmp_path: Path, initialize_from_run: bool,
) -> None:
    overrides = [f"paths.artifact_root={tmp_path / 'previous-runs'}"]
    if initialize_from_run:
        overrides.append("run.init_weights={role:artifact,path:ball_detection/train/previous/checkpoints/last.ckpt}")
    config = _compose(tmp_path, "train", overrides=overrides)
    validate_training(config)
    paths = BallRuntimePaths.from_config(config)
    run = BaseRunConfig.from_mapping(config.run, resolver=paths.resolver)
    if initialize_from_run:
        assert run.init_weights == tmp_path / "previous-runs/ball_detection/train/previous/checkpoints/last.ckpt"
    else:
        assert run.init_weights is None


@pytest.mark.parametrize("name", ["eval", "visualize", "evaluate_manifest"])
def test_historical_checkpoint_inputs_preserve_the_independent_backbone_root(tmp_path: Path, name: str) -> None:
    config = _compose(tmp_path, name, overrides=[f"paths.artifact_root={tmp_path / 'previous-runs'}"])
    paths = BallRuntimePaths.from_config(config)
    assert paths.resolver.roots.checkpoint_root == tmp_path / "ckpt"
    if name == "evaluate_manifest":
        manifest = load_evaluation_manifest(PROJECT_ROOT / config.manifest_path, resolver=paths.resolver)
        assert all(model.checkpoint.is_relative_to(tmp_path / "previous-runs") for model in manifest.models)
    else:
        if name == "eval":
            section, key, location = config.run, "checkpoint_path", "run"
        else:
            section, key, location = config.visualization, "checkpoint", "visualization"
        reference = paths.checkpoint_input(section, key, path=location)
        assert reference.role is PathRole.ARTIFACT
        assert reference.path.is_relative_to(tmp_path / "previous-runs")


@pytest.mark.parametrize("name", ["stunet", "dinov3_rope"])
def test_retired_models_are_rejected(tmp_path: Path, name: str) -> None:
    config = _compose(tmp_path, "train")
    config.model.name = name
    with pytest.raises(ConfigurationError, match="unsupported heatmap model"):
        validate_training(config)


def test_rgb_model_input_is_rejected(tmp_path: Path) -> None:
    config = _compose(tmp_path, "train")
    config.model.input_mode = "rgb"
    with pytest.raises(ConfigurationError, match="RGB model inputs were removed"):
        validate_training(config)


@pytest.mark.parametrize("entry", ["train", "eval"])
def test_convnext_rejects_output_in_second_dataset_before_writing(tmp_path: Path, entry: str) -> None:
    root = tmp_path / "input" / "ball_detection/meiji"
    root.mkdir(parents=True)
    output = tmp_path / "alias"
    output.symlink_to(root, target_is_directory=True)
    overrides = [
        f"paths.data_root={root.parents[1]}", f"paths.output_root={output}", "run.output_dir=report",
    ]
    cfg = _compose(tmp_path, entry, overrides=overrides)
    with pytest.raises(ConfigurationError, match="outside.*dataset"):
        (validate_training if entry == "train" else validate_eval)(cfg)
    # The ordinary task validator runs after Hydra opens the job log.
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs")):
        full = compose(config_name=entry, overrides=overrides, return_hydra_config=True)
    callback = instantiate(full.hydra.callbacks.check_ball_output)
    with pytest.raises(SystemExit, match="outside.*dataset"):
        callback.on_run_start(full)
    # An explicit Hydra override can point inside a dataset even with a safe run directory.
    full.paths.output_root = str(tmp_path)
    full.hydra.run.dir = str(tmp_path / "report/hydra")
    callback.on_run_start(full)
    full.hydra.run.dir = str(output / "logs")
    with pytest.raises(SystemExit, match="outside.*dataset"):
        callback.on_run_start(full)
    assert not (root / "report").exists() and not (root / "logs").exists()


@pytest.mark.parametrize(
    "entry", ["preview_heatmaps", "preview_augmentation", "visualize", "visualize_annotation_correction"]
)
def test_display_rejects_writes_to_the_selected_dataset(tmp_path: Path, entry: str) -> None:
    from src.tasks.ball_detection.visualization.presentation.annotation_correction_config import (
        build_runtime_config,
    )

    data = tmp_path / "inputs"
    dataset = data / "ball_detection" / ("tracknet" if entry == "visualize" else "web")
    dataset.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(dataset, target_is_directory=True)
    section = "preview" if entry.startswith("preview") else "run"
    overrides = [f"paths.data_root={data}", f"paths.output_root={alias}", f"{section}.output_dir=images"]
    if entry == "visualize_annotation_correction":
        overrides.append(f"paths.campaign_dir={tmp_path}")
    cfg = _compose(tmp_path, entry, overrides=overrides)
    with pytest.raises(ConfigurationError, match="outside.*dataset"):
        if entry == "visualize":
            validate_visualization(cfg)
        elif entry == "visualize_annotation_correction":
            build_runtime_config(cfg)
        else:
            validate_preview(cfg)

    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"), version_base="1.3"
    ):
        full = compose(config_name=entry, overrides=overrides, return_hydra_config=True)
    callback = instantiate(full.hydra.callbacks.check_ball_output)
    # Resolve the actual YAML expression before testing explicit Hydra overrides.
    full.paths.project_root = str(tmp_path / "project")
    full.paths.output_root = "outputs"
    assert Path(full.hydra.run.dir) == tmp_path / "project/outputs/images/hydra"
    callback.on_run_start(full)
    full.paths.output_root = str(tmp_path / "reports")
    assert Path(full.hydra.run.dir) == tmp_path / "reports/images/hydra"
    callback.on_run_start(full)
    full.paths.output_root = str(tmp_path)
    full.hydra.run.dir = str(alias / "log")
    with pytest.raises(SystemExit, match="outside.*dataset"):
        callback.on_run_start(full)
    assert not list(dataset.iterdir())

    full.paths.output_root = str(tmp_path / "outputs")
    full.hydra.run.dir = str(tmp_path / "outputs" / "images" / "hydra")
    callback.on_run_start(full)
    full.hydra.run.dir = str(tmp_path / "other" / "log")
    with pytest.raises(SystemExit, match="output path is outside its root"):
        callback.on_run_start(full)
    assert not (tmp_path / "other").exists()


def test_holdout_rejects_nested_report_before_creating_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from tests.benchmarks.ball_detection import detection_holdout

    dataset = tmp_path / "meiji"
    dataset.mkdir()
    report = dataset / "results"
    monkeypatch.setattr(sys, "argv", [
        "detection_holdout", "--phase", "preflight", "--meiji", str(dataset), "--report", str(report),
        "--poses", str(tmp_path), "--baseline", "baseline", "--treatment", "treatment",
    ])
    with pytest.raises(ValueError, match="outside.*dataset"):
        detection_holdout.main()
    assert not report.exists()
