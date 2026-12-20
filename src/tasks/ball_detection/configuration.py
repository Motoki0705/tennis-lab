"""Strict configuration and path contracts for ball-detection runtimes."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Any, Literal, cast

from hydra.experimental.callback import Callback
from omegaconf import DictConfig, OmegaConf

from src.tasks.base.configuration import (
    BaseRunConfig,
    BaseTrainingConfig,
    CheckpointInput,
    resolve_checkpoint_input,
)
from src.utils.configuration import (
    ConfigurationTypeError,
    MissingConfigurationKeyError,
    PathContractError,
    PathResolver,
    PathRole,
    RuntimePathRoots,
    SemanticConfigurationError,
    UnknownConfigurationKeyError,
)
from src.utils.hydra import register_boundary_validator
from src.utils.paths import PROJECT_ROOT

ConfigMapping = Mapping[str, Any]


def as_mapping(value: object, *, path: str) -> ConfigMapping:
    """Return a resolved mapping with string keys only."""
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise ConfigurationTypeError(
            f"{path}: expected mapping, got {type(value).__name__}."
        )
    if any(not isinstance(key, str) for key in value):
        raise ConfigurationTypeError(f"{path}: all keys must be strings.")
    return cast(ConfigMapping, value)


def exact_mapping(
    value: object,
    *,
    path: str,
    required: set[str],
    optional: frozenset[str] | set[str] = frozenset(),
) -> ConfigMapping:
    """Reject missing and unknown keys and return a plain mapping."""
    mapping = as_mapping(value, path=path)
    missing = sorted(required - set(mapping))
    if missing:
        raise MissingConfigurationKeyError(
            "Missing required configuration key(s): "
            + ", ".join(f"{path}.{key}" for key in missing)
            + "."
        )
    unknown = sorted(set(mapping) - required - optional)
    if unknown:
        raise UnknownConfigurationKeyError(
            "Unknown configuration key(s): "
            + ", ".join(f"{path}.{key}" for key in unknown)
            + "."
        )
    return mapping


def typed(
    mapping: ConfigMapping,
    key: str,
    expected: type[object] | tuple[type[object], ...],
    *,
    path: str,
) -> object:
    """Read a required exact-typed value."""
    if key not in mapping:
        raise MissingConfigurationKeyError(
            f"Missing required configuration key: {path}.{key}."
        )
    accepted = expected if isinstance(expected, tuple) else (expected,)
    value = mapping[key]
    if type(value) not in accepted:
        names = " | ".join(item.__name__ for item in accepted)
        raise ConfigurationTypeError(
            f"{path}.{key}: expected {names}, got {type(value).__name__}."
        )
    return value


def sequence(
    value: object, *, path: str, length: int | None = None
) -> tuple[object, ...]:
    """Validate a non-string sequence."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigurationTypeError(
            f"{path}: expected sequence, got {type(value).__name__}."
        )
    result = tuple(value)
    if length is not None and len(result) != length:
        raise SemanticConfigurationError(
            f"{path}: expected {length} items, got {len(result)}."
        )
    return result


def typed_sequence(
    value: object,
    *,
    path: str,
    item_type: type[object] | tuple[type[object], ...],
    length: int | None = None,
) -> tuple[object, ...]:
    """Validate a fixed or variable-length sequence with exact item types."""
    result = sequence(value, path=path, length=length)
    accepted = item_type if isinstance(item_type, tuple) else (item_type,)
    for index, item in enumerate(result):
        if type(item) not in accepted:
            names = " | ".join(candidate.__name__ for candidate in accepted)
            raise ConfigurationTypeError(
                f"{path}[{index}]: expected {names}, got {type(item).__name__}."
            )
    return result


def _required_sequence(
    mapping: ConfigMapping,
    key: str,
    *,
    path: str,
    item_type: type[object] | tuple[type[object], ...],
    length: int | None = None,
) -> tuple[object, ...]:
    return typed_sequence(
        typed(mapping, key, (list, tuple), path=path),
        path=f"{path}.{key}",
        item_type=item_type,
        length=length,
    )


def _required_number(mapping: ConfigMapping, key: str, *, path: str) -> float:
    return float(cast(float | int, typed(mapping, key, (float, int), path=path)))


def _optional_number(mapping: ConfigMapping, key: str, *, path: str) -> float | None:
    value = typed(mapping, key, (float, int, type(None)), path=path)
    return None if value is None else float(cast(float | int, value))


def _positive(value: float | int, *, path: str, allow_zero: bool = False) -> None:
    invalid = not math.isfinite(value) or (value < 0 if allow_zero else value <= 0)
    if invalid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise SemanticConfigurationError(f"{path} must be {qualifier}.")


def _validate_rgb(mapping: ConfigMapping, key: str, *, path: str) -> None:
    values = _required_sequence(
        mapping,
        key,
        path=path,
        item_type=int,
        length=3,
    )
    if any(cast(int, value) < 0 or cast(int, value) > 255 for value in values):
        raise SemanticConfigurationError(
            f"{path}.{key} must contain RGB integers in [0, 255]."
        )


def _validate_relative_child(value: object, *, path: str) -> str:
    relative = cast(str, value)
    if type(value) is not str or not relative.strip() or relative != relative.strip():
        raise ConfigurationTypeError(
            f"{path}: expected non-empty trimmed str, got {type(value).__name__}."
        )
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise SemanticConfigurationError(
            f"{path} must be a non-escaping relative path, got {relative!r}."
        )
    return relative


@dataclass(frozen=True, slots=True)
class BallRuntimePaths:
    """All shared root roles and the derived-path resolver."""

    resolver: PathResolver

    @classmethod
    def from_config(cls, config: object) -> BallRuntimePaths:
        root = as_mapping(config, path="configuration")
        paths = typed(root, "paths", (dict, DictConfig), path="configuration")
        roots = RuntimePathRoots.from_mapping(
            as_mapping(paths, path="paths"), repository_root=PROJECT_ROOT
        )
        return cls(PathResolver(roots))

    def data(self, relative: str) -> Path:
        resolved: Path = self.resolver.resolve(PathRole.DATA, relative)
        return resolved

    def project(self, relative: str) -> Path:
        resolved: Path = self.resolver.resolve(PathRole.PROJECT, relative)
        return resolved

    def checkpoint(self, relative: str) -> Path:
        resolved: Path = self.resolver.resolve(PathRole.CHECKPOINT, relative)
        return resolved

    def checkpoint_input(self, mapping: ConfigMapping, key: str, *, path: str) -> CheckpointInput:
        declared = resolve_checkpoint_input(mapping, key, path=path, resolver=self.resolver)
        if declared is None:
            raise SemanticConfigurationError(f"{path}.{key}: checkpoint input is required.")
        return declared

    def output(self, relative: str) -> Path:
        resolved: Path = self.resolver.resolve(PathRole.OUTPUT, relative)
        return resolved

    def hydra_output(self, absolute: str) -> Path:
        """Hydra supplies a resolved directory, including explicit run overrides."""
        resolved: Path = self.resolver.validate(PathRole.OUTPUT, Path(absolute))
        return resolved

    def artifact(self, relative: str) -> Path:
        resolved: Path = self.resolver.resolve(PathRole.ARTIFACT, relative)
        return resolved

    def cache(self, relative: str) -> Path:
        resolved: Path = self.resolver.resolve(PathRole.CACHE, relative)
        return resolved

    def external_asset(self, relative: str) -> Path:
        resolved: Path = self.resolver.resolve(PathRole.EXTERNAL_ASSET, relative)
        return resolved


@dataclass(frozen=True, slots=True)
class DetailedEvaluationConfig:
    """Typed values consumed by the detailed checkpoint evaluator."""

    splits: tuple[Literal["val", "test"], ...]
    output_json_name: str
    max_batches_per_split: int | None
    edge_threshold_ratio: float

    @classmethod
    def from_config(cls, config: object) -> DetailedEvaluationConfig:
        root = as_mapping(config, path="configuration")
        evaluation = exact_mapping(
            typed(root, "evaluation", (dict, DictConfig), path="configuration"),
            path="evaluation",
            required={
                "splits",
                "output_json_name",
                "max_batches_per_split",
                "analysis",
            },
        )
        raw_splits = _required_sequence(
            evaluation, "splits", path="evaluation", item_type=str
        )
        splits = tuple(cast(str, split) for split in raw_splits)
        if not splits or len(set(splits)) != len(splits):
            raise SemanticConfigurationError(
                "evaluation.splits must be a non-empty sequence without duplicates."
            )
        if any(split not in {"val", "test"} for split in splits):
            raise SemanticConfigurationError(
                "evaluation.splits may contain only 'val' and 'test'."
            )
        output_json_name = cast(
            str,
            typed(evaluation, "output_json_name", str, path="evaluation"),
        )
        _validate_relative_child(output_json_name, path="evaluation.output_json_name")
        raw_max_batches = typed(
            evaluation,
            "max_batches_per_split",
            (int, type(None)),
            path="evaluation",
        )
        max_batches = None if raw_max_batches is None else cast(int, raw_max_batches)
        if max_batches is not None:
            _positive(max_batches, path="evaluation.max_batches_per_split")
        analysis = exact_mapping(
            evaluation["analysis"],
            path="evaluation.analysis",
            required={"edge_threshold_ratio"},
        )
        edge_threshold = _required_number(
            analysis, "edge_threshold_ratio", path="evaluation.analysis"
        )
        if not 0.0 <= edge_threshold <= 0.5:
            raise SemanticConfigurationError(
                "evaluation.analysis.edge_threshold_ratio must be in [0, 0.5]."
            )
        return cls(
            splits=cast(tuple[Literal["val", "test"], ...], splits),
            output_json_name=output_json_name,
            max_batches_per_split=max_batches,
            edge_threshold_ratio=edge_threshold,
        )


_COMMON_MODEL = {
    "name",
    "input_mode",
    "in_channels",
    "num_classes",
    "num_frames",
    "input_layout",
}


def validate_model(
    config: object, *, paths: BallRuntimePaths | None = None
) -> ConfigMapping:
    """Validate the retained ConvNeXt heatmap model; direct coordinates have their own typed API."""
    root = as_mapping(config, path="configuration")
    model = as_mapping(typed(root, "model", (dict, DictConfig), path="configuration"), path="model")
    name = typed(model, "name", str, path="model")
    if name != "conv_next_unet":
        raise SemanticConfigurationError(
            f"model.name: unsupported heatmap model {name!r}; use conv_next_unet."
        )
    model = exact_mapping(model, path="model", required=_COMMON_MODEL | {
        "dims", "depth", "drop_path_prob", "mdd_a", "mdd_b",
    })
    for key in ("in_channels", "num_classes", "num_frames", "depth"):
        _positive(cast(int, typed(model, key, int, path="model")), path=f"model.{key}")
    if typed(model, "input_mode", str, path="model") != "mdd":
        raise SemanticConfigurationError("model.input_mode must be 'mdd'; RGB model inputs were removed")
    if typed(model, "input_layout", str, path="model") != "bcthw":
        raise SemanticConfigurationError("model.input_layout must be 'bcthw'")
    if model["in_channels"] != 2 or model["num_classes"] != 1:
        raise SemanticConfigurationError("ConvNeXt requires two MDD channels and one heatmap class")
    _required_number(model, "mdd_a", path="model")
    _required_number(model, "mdd_b", path="model")
    dims = _required_sequence(model, "dims", path="model", item_type=int, length=4)
    for value in dims:
        _positive(cast(int, value), path="model.dims")
    if not 0 <= _required_number(model, "drop_path_prob", path="model") < 1:
        raise SemanticConfigurationError("model.drop_path_prob must be in [0, 1)")
    return model


_AUGMENTATION_FIELDS: Mapping[str, set[str]] = {
    "camera_rotation": {
        "enabled",
        "prob",
        "max_center_angle_deg",
        "max_angular_velocity_deg_per_frame",
        "border_mode",
    },
    "horizontal_flip": {"enabled", "prob"},
    "affine": {
        "enabled",
        "prob",
        "rotation_deg_range",
        "scale_range",
        "translate_x_ratio_range",
        "translate_y_ratio_range",
        "shear_x_deg_range",
        "shear_y_deg_range",
        "border_mode",
    },
    "scale_and_crop": {"enabled", "prob", "scale_range", "border_mode"},
    "ball_area_zero_mask": {
        "enabled",
        "prob",
        "mask_width_ratio_range",
        "mask_height_ratio_range",
        "num_frames_range",
    },
    "brightness_gain": {"enabled", "jitter"},
    "contrast": {"enabled", "jitter"},
    "gamma": {"enabled", "jitter"},
    "gaussian_noise": {"enabled", "std"},
    "gaussian_blur": {"enabled", "prob", "kernel_size"},
    "normalize_imagenet": {"enabled", "mean", "std"},
}


def validate_augmentation(value: object) -> ConfigMapping:
    augmentation = exact_mapping(
        value, path="data.augmentation", required=set(_AUGMENTATION_FIELDS)
    )
    for name, fields in _AUGMENTATION_FIELDS.items():
        section = exact_mapping(
            augmentation[name], path=f"data.augmentation.{name}", required=fields
        )
        typed(section, "enabled", bool, path=f"data.augmentation.{name}")
    probability_sections = (
        "camera_rotation",
        "horizontal_flip",
        "affine",
        "scale_and_crop",
        "ball_area_zero_mask",
        "gaussian_blur",
    )
    for name in probability_sections:
        section = as_mapping(augmentation[name], path=f"data.augmentation.{name}")
        probability = _required_number(
            section, "prob", path=f"data.augmentation.{name}"
        )
        if not 0.0 <= probability <= 1.0:
            raise SemanticConfigurationError(
                f"data.augmentation.{name}.prob must be in [0, 1]."
            )
    for name in ("camera_rotation", "affine", "scale_and_crop"):
        section = as_mapping(augmentation[name], path=f"data.augmentation.{name}")
        typed(section, "border_mode", str, path=f"data.augmentation.{name}")
    camera_rotation = as_mapping(
        augmentation["camera_rotation"], path="data.augmentation.camera_rotation"
    )
    _required_number(
        camera_rotation,
        "max_center_angle_deg",
        path="data.augmentation.camera_rotation",
    )
    _required_number(
        camera_rotation,
        "max_angular_velocity_deg_per_frame",
        path="data.augmentation.camera_rotation",
    )
    affine = as_mapping(augmentation["affine"], path="data.augmentation.affine")
    for key in (
        "rotation_deg_range",
        "scale_range",
        "translate_x_ratio_range",
        "translate_y_ratio_range",
        "shear_x_deg_range",
        "shear_y_deg_range",
    ):
        _required_sequence(
            affine,
            key,
            path="data.augmentation.affine",
            item_type=(float, int),
            length=2,
        )
    scale_crop = as_mapping(
        augmentation["scale_and_crop"], path="data.augmentation.scale_and_crop"
    )
    _required_sequence(
        scale_crop,
        "scale_range",
        path="data.augmentation.scale_and_crop",
        item_type=(float, int),
        length=2,
    )
    zero_mask = as_mapping(
        augmentation["ball_area_zero_mask"],
        path="data.augmentation.ball_area_zero_mask",
    )
    for key in ("mask_width_ratio_range", "mask_height_ratio_range"):
        _required_sequence(
            zero_mask,
            key,
            path="data.augmentation.ball_area_zero_mask",
            item_type=(float, int),
            length=2,
        )
    _required_sequence(
        zero_mask,
        "num_frames_range",
        path="data.augmentation.ball_area_zero_mask",
        item_type=int,
        length=2,
    )
    for name in ("brightness_gain", "contrast", "gamma"):
        section = as_mapping(augmentation[name], path=f"data.augmentation.{name}")
        _required_number(section, "jitter", path=f"data.augmentation.{name}")
    noise = as_mapping(
        augmentation["gaussian_noise"], path="data.augmentation.gaussian_noise"
    )
    _required_number(noise, "std", path="data.augmentation.gaussian_noise")
    blur = as_mapping(
        augmentation["gaussian_blur"], path="data.augmentation.gaussian_blur"
    )
    _positive(
        cast(
            int, typed(blur, "kernel_size", int, path="data.augmentation.gaussian_blur")
        ),
        path="data.augmentation.gaussian_blur.kernel_size",
    )
    normalize = as_mapping(
        augmentation["normalize_imagenet"],
        path="data.augmentation.normalize_imagenet",
    )
    for key in ("mean", "std"):
        _required_sequence(
            normalize,
            key,
            path="data.augmentation.normalize_imagenet",
            item_type=(float, int),
            length=3,
        )
    return augmentation


def require_external_outputs(roots: Iterable[Path | str], *outputs: Path) -> None:
    """An additional file invalidates the dataset inventory on its next open."""
    destinations = [output.resolve() for output in outputs]
    for root in roots:
        source = Path(root).resolve()
        for destination in destinations:
            if destination.is_relative_to(source):
                raise PathContractError(
                    f"Output {destination} must be outside the input dataset {source}"
                )


def check_convnext_outputs(config: DictConfig, *outputs: Path) -> None:
    paths = BallRuntimePaths.from_config({"paths": config.paths})
    require_external_outputs(
        (paths.data(spec.root) for spec in config.data.datasets), *outputs
    )


class CheckHydraOutput(Callback):
    """Check the log location before Hydra creates its directory and file."""

    def on_run_start(self, config: DictConfig, **kwargs: Any) -> None:
        try:
            paths = BallRuntimePaths.from_config({"paths": config.paths})
            check_convnext_outputs(config, paths.hydra_output(config.hydra.run.dir))
        except PathContractError as error:
            # Hydra downgrades ordinary callback exceptions to warnings.
            raise SystemExit(str(error)) from error


def _validate_selection(data: ConfigMapping, paths: BallRuntimePaths | None) -> None:
    from src.tasks.ball_detection.data.selection import Selection

    _positive(cast(int, typed(data, "train_stride", int, path="data")), path="data.train_stride")
    stride = typed(data, "eval_stride", (int, type(None)), path="data")
    if stride is not None:
        _positive(cast(int, stride), path="data.eval_stride")
    if data["train_sampling"] is not None:
        path = "data.train_sampling"
        sampling = exact_mapping(data["train_sampling"], path=path, required={"windows_per_epoch", "seed", "source_weights"})
        _positive(cast(int, typed(sampling, "windows_per_epoch", int, path=path)), path=f"{path}.windows_per_epoch")
        _positive(cast(int, typed(sampling, "seed", int, path=path)), path=f"{path}.seed", allow_zero=True)
    try:
        selection = Selection.from_data(data)
    except ValueError as error:
        raise SemanticConfigurationError(f"data: {error}") from error
    if paths is not None:
        for spec in selection.datasets:
            paths.data(spec.root)


def validate_data(
    config: object, *, paths: BallRuntimePaths | None = None
) -> ConfigMapping:
    """Validate the selected data variant and its role-relative paths."""
    root = as_mapping(config, path="configuration")
    data = as_mapping(
        typed(root, "data", (dict, DictConfig), path="configuration"), path="data"
    )
    required = {
        "datasets", "teacher", "train_sampling", "train_stride", "eval_stride",
        "batch_size",
        "num_workers",
        "pin_memory",
        "image_size",
        "heatmap_size",
        "sigma_ratio",
        "max_instances",
        "augmentation",
    }
    data = exact_mapping(data, path="data", required=required)
    if "augmentation" in data:
        validate_augmentation(data["augmentation"])
    for key in ("num_workers", "max_instances"):
        _positive(
            cast(int, typed(data, key, int, path="data")),
            path=f"data.{key}",
            allow_zero=key == "num_workers",
        )
    typed(data, "pin_memory", bool, path="data")
    for key in ("image_size", "heatmap_size"):
        values = _required_sequence(data, key, path="data", item_type=int, length=2)
        for index, value in enumerate(values):
            _positive(cast(int, value), path=f"data.{key}[{index}]")
    _positive(
        _required_number(data, "sigma_ratio", path="data"), path="data.sigma_ratio"
    )
    _positive(
        cast(int, typed(data, "batch_size", int, path="data")),
        path="data.batch_size",
    )
    _validate_selection(data, paths)
    return data


def validate_candidate_settings(value: object) -> ConfigMapping:
    """The campaign candidate metric is fixed; no compatibility defaults."""
    expected: dict[str, int | float | bool] = {
        "max_candidates": 8, "nms_kernel": 5, "patch_size": 5,
        "subpixel_refine": True, "radius_source_px": 20.0,
    }
    settings = exact_mapping(value, path="training.validation_candidates", required=set(expected))
    for key, required in expected.items():
        actual = typed(settings, key, (int, float) if type(required) is float else type(required),
                       path="training.validation_candidates")
        if actual != required:
            raise SemanticConfigurationError(f"training.validation_candidates.{key} must be {required!r}")
    return settings


def validate_epoch_candidate_policy(config: DictConfig) -> None:
    """Every detector training entry must validate and retain every epoch."""
    training = as_mapping(config.training, path="training")
    validate_candidate_settings(typed(training, "validation_candidates", (dict, DictConfig), path="training"))
    checkpoint = as_mapping(training["checkpoint"], path="training.checkpoint")
    trainer = as_mapping(training["trainer"], path="training.trainer")
    if checkpoint["enabled"] is not True or checkpoint["save_top_k"] != -1:
        raise SemanticConfigurationError("Ball training must keep every epoch: checkpoint.enabled=true, save_top_k=-1")
    if trainer["check_val_every_n_epoch"] != 1:
        raise SemanticConfigurationError("Ball candidate recall must be validated every epoch")
    fields = {field for _, field, _, _ in Formatter().parse(checkpoint["filename"])}
    if "epoch" not in fields:
        raise SemanticConfigurationError("Ball checkpoint.filename must include {epoch} to retain every epoch")


def validate_training(config: DictConfig) -> None:
    """Validate a complete ball detection training composition."""
    root = exact_mapping(
        config,
        path="configuration",
        required={"paths", "model", "data", "loss", "metrics", "training", "run"},
    )
    paths = BallRuntimePaths.from_config(config)
    validate_model(config, paths=paths)
    validate_data(config, paths=paths)
    loss = exact_mapping(
        typed(root, "loss", (dict, DictConfig), path="configuration"),
        path="loss",
        required={"name", "gamma"},
    )
    typed(loss, "name", str, path="loss")
    _required_number(loss, "gamma", path="loss")
    metrics = exact_mapping(
        typed(root, "metrics", (dict, DictConfig), path="configuration"),
        path="metrics",
        required={
            "peak_threshold",
            "ball_distance_threshold",
            "nms_kernel",
            "max_predictions_per_frame",
            "subpixel_refine",
        },
    )
    _validate_metrics(metrics)
    run = exact_mapping(
        root["run"],
        path="run",
        required={
            "output_dir",
            "seed",
            "gpus",
            "resume",
            "init_weights",
            "fast_dev_run",
            "dry_run",
            "test_after_fit",
            "artifact_store",
        },
    )
    training = as_mapping(root["training"], path="training")
    training_fields = {
        "trainer",
        "learning_rate",
        "weight_decay",
        "warmup_steps",
        "warmup_epochs",
        "min_lr",
        "steps_per_epoch",
        "optimizer",
        "compile",
        "matmul_precision",
        "allow_tf32",
        "checkpoint",
        "early_stopping",
        "lr_monitor",
        "qualitative_logging",
        "qualitative_rendering",
        "gan",
        "validation_candidates",
    }
    training = exact_mapping(training, path="training", required=training_fields)
    optimizer = exact_mapping(
        training["optimizer"], path="training.optimizer", required={"name", "betas"}
    )
    exact_mapping(
        training["compile"],
        path="training.compile",
        required={"enabled", "backend", "mode", "fullgraph", "dynamic"},
    )
    typed(optimizer, "name", str, path="training.optimizer")
    trainer = exact_mapping(
        training["trainer"],
        path="training.trainer",
        required={
            "max_epochs",
            "gradient_clip_val",
            "deterministic",
            "precision",
            "log_every_n_steps",
            "check_val_every_n_epoch",
            "accumulate_grad_batches",
            "reload_dataloaders_every_n_epochs",
            "enable_progress_bar",
            "enable_model_summary",
            "benchmark",
        },
    )
    typed(trainer, "benchmark", bool, path="training.trainer")
    exact_mapping(
        training["checkpoint"],
        path="training.checkpoint",
        required={"enabled", "filename", "monitor", "mode", "save_top_k", "save_last"},
    )
    early_stopping = exact_mapping(
        training["early_stopping"],
        path="training.early_stopping",
        required={
            "enabled",
            "monitor",
            "mode",
            "patience",
            "min_delta",
            "check_on_train_epoch_end",
        },
    )
    exact_mapping(
        training["lr_monitor"],
        path="training.lr_monitor",
        required={"enabled", "interval"},
    )
    exact_mapping(
        training["qualitative_logging"],
        path="training.qualitative_logging",
        required={
            "enabled",
            "every_n_epochs",
            "num_samples",
            "selection_mode",
            "selected_indices",
        },
    )
    qualitative_rendering = exact_mapping(
        training["qualitative_rendering"],
        path="training.qualitative_rendering",
        required={"fps", "draw", "layout"},
    )
    fps = _required_number(
        qualitative_rendering, "fps", path="training.qualitative_rendering"
    )
    _positive(fps, path="training.qualitative_rendering.fps")
    _validate_draw_style(
        qualitative_rendering["draw"], path="training.qualitative_rendering.draw"
    )
    _validate_layout_style(
        qualitative_rendering["layout"], path="training.qualitative_rendering.layout"
    )
    gan = exact_mapping(
        training["gan"],
        path="training.gan",
        required={
            "enabled",
            "target_weight",
            "warmup_epochs",
            "generator_gradient_clip_val",
            "discriminator_gradient_clip_val",
            "soft_argmax_temperature",
            "transition",
            "discriminator",
        },
    )
    gan_enabled = cast(bool, typed(gan, "enabled", bool, path="training.gan"))
    if gan_enabled:
        if trainer["gradient_clip_val"] is not None:
            raise SemanticConfigurationError(
                "training.trainer.gradient_clip_val must be null when "
                "training.gan.enabled=true."
            )
        early_stopping_enabled = cast(
            bool,
            typed(
                early_stopping,
                "enabled",
                bool,
                path="training.early_stopping",
            ),
        )
        if early_stopping_enabled:
            raise SemanticConfigurationError(
                "training.early_stopping.enabled must be false when "
                "training.gan.enabled=true."
            )
    exact_mapping(
        gan["transition"], path="training.gan.transition", required={"start_epoch"}
    )
    discriminator = exact_mapping(
        gan["discriminator"],
        path="training.gan.discriminator",
        required={
            "name",
            "hidden_dim",
            "num_layers",
            "num_heads",
            "ffn_dim",
            "ffn_type",
            "dropout",
            "rope_dim",
            "rope_theta",
            "max_seq_len",
            "invalid_init_std",
            "cls_init_std",
        },
    )
    for key in (
        "hidden_dim",
        "num_layers",
        "num_heads",
        "ffn_dim",
        "rope_dim",
        "max_seq_len",
    ):
        _positive(
            cast(
                int, typed(discriminator, key, int, path="training.gan.discriminator")
            ),
            path=f"training.gan.discriminator.{key}",
        )
    typed(discriminator, "name", str, path="training.gan.discriminator")
    typed(discriminator, "ffn_type", str, path="training.gan.discriminator")
    for key in ("dropout", "rope_theta", "invalid_init_std", "cls_init_std"):
        _required_number(discriminator, key, path="training.gan.discriminator")
    soft_argmax_temperature = _required_number(
        gan, "soft_argmax_temperature", path="training.gan"
    )
    _positive(
        soft_argmax_temperature,
        path="training.gan.soft_argmax_temperature",
    )
    # Task-owned maps are exact-closed before the shared projections parse them.
    output = BaseRunConfig.from_mapping(run, resolver=paths.resolver).output_dir
    check_convnext_outputs(config, output, output / "config.yaml", output / "data.json", output / "logs")
    BaseTrainingConfig.from_validated_task_mapping(training)
    validate_epoch_candidate_policy(config)


def _validate_metrics(metrics: ConfigMapping) -> None:
    peak = _required_number(metrics, "peak_threshold", path="metrics")
    distance = _required_number(metrics, "ball_distance_threshold", path="metrics")
    if peak < 0.0 or distance < 0.0:
        raise SemanticConfigurationError("metrics thresholds must be non-negative.")
    nms_kernel = cast(int, typed(metrics, "nms_kernel", int, path="metrics"))
    if nms_kernel <= 0 or nms_kernel % 2 == 0:
        raise SemanticConfigurationError("metrics.nms_kernel must be positive and odd.")
    _positive(
        cast(
            int,
            typed(
                metrics,
                "max_predictions_per_frame",
                int,
                path="metrics",
            ),
        ),
        path="metrics.max_predictions_per_frame",
    )
    typed(metrics, "subpixel_refine", bool, path="metrics")


def _validate_draw_style(value: object, *, path: str) -> ConfigMapping:
    draw = exact_mapping(
        value,
        path=path,
        required={
            "gt_radius",
            "pred_radius",
            "thickness",
            "gt_color_rgb",
            "pred_color_rgb",
            "text_color_rgb",
            "muted_text_color_rgb",
        },
    )
    for key in ("gt_radius", "pred_radius", "thickness"):
        _positive(cast(int, typed(draw, key, int, path=path)), path=f"{path}.{key}")
    for key in (
        "gt_color_rgb",
        "pred_color_rgb",
        "text_color_rgb",
        "muted_text_color_rgb",
    ):
        _validate_rgb(draw, key, path=path)
    return draw


def _validate_layout_style(value: object, *, path: str) -> ConfigMapping:
    layout = exact_mapping(
        value,
        path=path,
        required={
            "header_height",
            "tile_gap",
            "text_scale",
            "text_thickness",
            "background_rgb",
            "panel_label_height",
        },
    )
    for key in (
        "header_height",
        "tile_gap",
        "text_thickness",
        "panel_label_height",
    ):
        _positive(
            cast(int, typed(layout, key, int, path=path)),
            path=f"{path}.{key}",
            allow_zero=key == "tile_gap",
        )
    _positive(
        _required_number(layout, "text_scale", path=path), path=f"{path}.text_scale"
    )
    _validate_rgb(layout, "background_rgb", path=path)
    return layout


def validate_overlay(value: object) -> ConfigMapping:
    """Validate explicit overlay marker and frame-sampling settings."""
    path = "visualization.overlay"
    overlay = exact_mapping(
        value, path=path, required={"output_width", "frame_stride", "styles", "ring", "trail"},
    )
    for key in ("output_width", "frame_stride"):
        _positive(cast(int, typed(overlay, key, int, path=path)), path=f"{path}.{key}")
    styles = _required_sequence(overlay, "styles", path=path, item_type=str)
    if not styles or len(set(styles)) != len(styles) or set(styles) - {"point", "ring", "trail"}:
        raise SemanticConfigurationError(f"{path}.styles must be a nonempty unique list of point/ring/trail")
    for name, dimensions, opacity_key in (
        ("ring", {"radius", "thickness", "center_radius", "glow_radius"}, "glow_opacity"),
        ("trail", {"radius", "length", "thickness"}, "opacity"),
    ):
        style_path = f"{path}.{name}"
        style = exact_mapping(overlay[name], path=style_path, required=dimensions | {opacity_key})
        for key in dimensions:
            _positive(cast(int, typed(style, key, int, path=style_path)), path=f"{style_path}.{key}")
        opacity = _required_number(style, opacity_key, path=style_path)
        if not 0 <= opacity <= 1:
            raise SemanticConfigurationError(f"{style_path}.{opacity_key} must be in [0, 1]")
    return overlay


def validate_display_data(config: object) -> ConfigMapping:
    """Validate image and heatmap settings independently of training selection."""
    root = as_mapping(config,path="configuration")
    data = exact_mapping(root["data"], path="data", required={
        "image_size","heatmap_size","max_instances","sigma_ratio","augmentation",
    })
    validate_augmentation(data["augmentation"])
    for key in ("image_size","heatmap_size"):
        for axis,value in enumerate(_required_sequence(data,key,path="data",item_type=int,length=2)):
            _positive(cast(int,value),path=f"data.{key}[{axis}]")
    _positive(_required_number(data,"sigma_ratio",path="data"),path="data.sigma_ratio")
    _positive(cast(int,typed(data,"max_instances",int,path="data")),path="data.max_instances")
    return data


def _display_dataset(paths: BallRuntimePaths, value: str) -> Path:
    dataset = paths.data(value)
    from src.tasks.ball_detection.data.datasets.contracts import DATASETS

    if dataset.name not in DATASETS:
        raise SemanticConfigurationError(f"Expected a dataset directory named one of {DATASETS}")
    return dataset


class CheckDisplayOutput(Callback):
    """Reject a display log inside the selected dataset before Hydra opens it."""

    def __init__(self, dataset_dir: str) -> None:
        self.dataset_dir = dataset_dir

    def on_run_start(self, config: DictConfig, **kwargs: Any) -> None:
        try:
            roots = {f"{role.value}_root": config.paths[f"{role.value}_root"] for role in PathRole}
            paths = BallRuntimePaths.from_config({"paths": roots})
            log_dir = paths.hydra_output(config.hydra.run.dir)
            require_external_outputs([paths.data(self.dataset_dir)], log_dir)
        except PathContractError as error:
            raise SystemExit(str(error)) from error


def validate_visualization(config: DictConfig) -> None:
    """Validate visualization composition and all derived paths."""
    exact_mapping(
        config,
        path="configuration",
        required={"paths", "model", "data", "metrics", "visualization", "run"},
    )
    paths = BallRuntimePaths.from_config(config)
    validate_model(config, paths=paths)
    validate_display_data(config)
    root = as_mapping(config, path="configuration")
    run = exact_mapping(
        root["run"],
        path="run",
        required={"output_dir", "device"},
    )
    typed(run, "output_dir", str, path="run")
    typed(run, "device", str, path="run")
    metrics = exact_mapping(
        root["metrics"],
        path="metrics",
        required={
            "peak_threshold",
            "ball_distance_threshold",
            "nms_kernel",
            "max_predictions_per_frame",
            "subpixel_refine",
        },
    )
    _validate_metrics(metrics)
    vis = exact_mapping(
        root["visualization"],
        path="visualization",
        required={
            "dataset_dir",
            "clip_id",
            "checkpoint",
            "save",
            "fps",
            "window_stride",
            "inference_batch_size",
            "peak_threshold",
            "start_frame",
            "max_frames",
            "info",
            "strict",
            "weights_only",
            "draw",
            "layout",
            "grid",
            "overlay",
            "gif",
        },
    )
    for key in ("dataset_dir", "clip_id", "save"):
        typed(vis, key, str, path="visualization")
    fps = _optional_number(vis, "fps", path="visualization")
    if fps is None:
        if vis["layout"] != "overlay":
            raise SemanticConfigurationError("visualization.fps=null requires overlay layout")
    else:
        _positive(fps, path="visualization.fps")
    for key in ("window_stride", "inference_batch_size"):
        _positive(
            cast(int, typed(vis, key, int, path="visualization")),
            path=f"visualization.{key}",
        )
    _required_number(vis, "peak_threshold", path="visualization")
    _positive(
        cast(int, typed(vis, "start_frame", int, path="visualization")),
        path="visualization.start_frame",
        allow_zero=True,
    )
    max_frames = typed(vis, "max_frames", (int, type(None)), path="visualization")
    if max_frames is not None:
        _positive(cast(int, max_frames), path="visualization.max_frames")
    typed(vis, "info", bool, path="visualization")
    typed(vis, "strict", bool, path="visualization")
    typed(vis, "weights_only", bool, path="visualization")
    _validate_draw_style(vis["draw"], path="visualization.draw")
    if typed(vis, "layout", str, path="visualization") not in {"grid_2x2", "overlay"}:
        raise SemanticConfigurationError("visualization.layout must be 'grid_2x2' or 'overlay'")
    _validate_layout_style(vis["grid"], path="visualization.grid")
    validate_overlay(vis["overlay"])
    gif = exact_mapping(vis["gif"], path="visualization.gif", required={"loop"})
    _positive(
        cast(int, typed(gif, "loop", int, path="visualization.gif")),
        path="visualization.gif.loop",
        allow_zero=True,
    )
    dataset = _display_dataset(paths, cast(str, vis["dataset_dir"]))
    require_external_outputs(
        [dataset], paths.output(cast(str, run["output_dir"])), paths.artifact(cast(str, vis["save"]))
    )
    paths.checkpoint_input(vis, "checkpoint", path="visualization")


def validate_preview(config: DictConfig) -> None:
    """Validate augmentation/heatmap preview boundaries."""
    exact_mapping(
        config, path="configuration", required={"paths", "model", "data", "preview"}
    )
    paths = BallRuntimePaths.from_config(config)
    validate_model(config, paths=paths)
    validate_display_data(config)
    root = as_mapping(config, path="configuration")
    preview = as_mapping(root["preview"], path="preview")
    dataset = _display_dataset(paths, cast(str, typed(preview, "dataset_dir", str, path="preview")))
    common = {"dataset_dir", "split", "sample_indices", "max_samples", "output_dir", "draw", "layout"}
    if "ratios" in preview:
        preview = exact_mapping(preview, path="preview", required=common | {"ratios"})
        ratios = _required_sequence(
            preview, "ratios", path="preview", item_type=(float, int)
        )
        if not ratios or any(cast(float | int, value) <= 0 for value in ratios):
            raise SemanticConfigurationError(
                "preview.ratios must contain positive values."
            )
        draw = exact_mapping(
            preview["draw"],
            path="preview.draw",
            required={"gt_radius", "argmax_radius", "thickness"},
        )
        layout = exact_mapping(
            preview["layout"],
            path="preview.layout",
            required={
                "tile_gap",
                "header_height",
                "text_scale",
                "text_thickness",
                "background_rgb",
            },
        )
    else:
        preview = exact_mapping(preview, path="preview", required=common | {"seed"})
        typed(preview, "seed", int, path="preview")
        draw = exact_mapping(
            preview["draw"],
            path="preview.draw",
            required={"radius", "thickness"},
        )
        layout = exact_mapping(
            preview["layout"],
            path="preview.layout",
            required={
                "tile_gap",
                "row_gap",
                "header_height",
                "text_scale",
                "text_thickness",
                "background_rgb",
            },
        )
    split_name = cast(str, typed(preview, "split", str, path="preview"))
    if split_name not in {"train", "val", "test"}:
        raise SemanticConfigurationError("preview.split must be train, val, or test.")
    _required_sequence(preview, "sample_indices", path="preview", item_type=int)
    _positive(
        cast(int, typed(preview, "max_samples", int, path="preview")),
        path="preview.max_samples",
    )
    for key in draw:
        _positive(
            cast(int, typed(draw, key, int, path="preview.draw")),
            path=f"preview.draw.{key}",
        )
    for key in ("tile_gap", "header_height", "text_thickness"):
        _positive(
            cast(int, typed(layout, key, int, path="preview.layout")),
            path=f"preview.layout.{key}",
            allow_zero=key == "tile_gap",
        )
    if "row_gap" in layout:
        _positive(
            cast(int, typed(layout, "row_gap", int, path="preview.layout")),
            path="preview.layout.row_gap",
            allow_zero=True,
        )
    _positive(
        _required_number(layout, "text_scale", path="preview.layout"),
        path="preview.layout.text_scale",
    )
    _validate_rgb(layout, "background_rgb", path="preview.layout")
    output = paths.output(cast(str, typed(preview, "output_dir", str, path="preview")))
    require_external_outputs([dataset], output, output / "manifest.json")


def validate_eval(config: DictConfig) -> None:
    """Validate the detailed checkpoint evaluation boundary."""
    exact_mapping(
        config,
        path="configuration",
        required={
            "paths",
            "model",
            "data",
            "loss",
            "metrics",
            "training",
            "run",
            "evaluation",
        },
    )
    paths = BallRuntimePaths.from_config(config)
    validate_model(config, paths=paths)
    validate_data(config, paths=paths)
    root = as_mapping(config, path="configuration")
    training = _validate_eval_training_mapping(root["training"])
    BaseTrainingConfig.from_validated_task_mapping(training)
    loss = exact_mapping(root["loss"], path="loss", required={"name", "gamma"})
    typed(loss, "name", str, path="loss")
    _required_number(loss, "gamma", path="loss")
    metrics = exact_mapping(
        root["metrics"],
        path="metrics",
        required={
            "peak_threshold",
            "ball_distance_threshold",
            "nms_kernel",
            "max_predictions_per_frame",
            "subpixel_refine",
        },
    )
    _validate_metrics(metrics)
    run = exact_mapping(
        root["run"],
        path="run",
        required={
            "output_dir",
            "seed",
            "gpus",
            "checkpoint_path",
            "strict",
            "weights_only",
        },
    )
    typed(run, "output_dir", str, path="run")
    typed(run, "seed", int, path="run")
    _positive(
        cast(int, typed(run, "gpus", int, path="run")),
        path="run.gpus",
        allow_zero=True,
    )
    for key in ("strict", "weights_only"):
        typed(run, key, bool, path="run")
    output = paths.output(cast(str, run["output_dir"]))
    evaluation = DetailedEvaluationConfig.from_config(config)
    check_convnext_outputs(config, output, output / "config.yaml", output / evaluation.output_json_name)
    paths.checkpoint_input(run, "checkpoint_path", path="run")


def _validate_eval_training_mapping(value: object) -> ConfigMapping:
    """Exact-close the normal ball training section embedded in eval config."""
    training = exact_mapping(
        value,
        path="training",
        required={
            "trainer",
            "learning_rate",
            "weight_decay",
            "warmup_steps",
            "warmup_epochs",
            "min_lr",
            "steps_per_epoch",
            "optimizer",
            "compile",
            "matmul_precision",
            "allow_tf32",
            "checkpoint",
            "early_stopping",
            "lr_monitor",
            "qualitative_logging",
            "qualitative_rendering",
            "gan",
            "validation_candidates",
        },
    )
    validate_candidate_settings(training["validation_candidates"])
    exact_mapping(
        training["trainer"],
        path="training.trainer",
        required={
            "max_epochs",
            "gradient_clip_val",
            "deterministic",
            "precision",
            "log_every_n_steps",
            "check_val_every_n_epoch",
            "accumulate_grad_batches",
            "reload_dataloaders_every_n_epochs",
            "enable_progress_bar",
            "enable_model_summary",
            "benchmark",
        },
    )
    exact_mapping(
        training["compile"],
        path="training.compile",
        required={"enabled", "backend", "mode", "fullgraph", "dynamic"},
    )
    optimizer = exact_mapping(
        training["optimizer"],
        path="training.optimizer",
        required={"name", "betas"},
    )
    typed(optimizer, "name", str, path="training.optimizer")
    exact_mapping(
        training["checkpoint"],
        path="training.checkpoint",
        required={"enabled", "filename", "monitor", "mode", "save_top_k", "save_last"},
    )
    exact_mapping(
        training["early_stopping"],
        path="training.early_stopping",
        required={
            "enabled",
            "monitor",
            "mode",
            "patience",
            "min_delta",
            "check_on_train_epoch_end",
        },
    )
    exact_mapping(
        training["lr_monitor"],
        path="training.lr_monitor",
        required={"enabled", "interval"},
    )
    exact_mapping(
        training["qualitative_logging"],
        path="training.qualitative_logging",
        required={
            "enabled",
            "every_n_epochs",
            "num_samples",
            "selection_mode",
            "selected_indices",
        },
    )
    qualitative_rendering = exact_mapping(
        training["qualitative_rendering"],
        path="training.qualitative_rendering",
        required={"fps", "draw", "layout"},
    )
    _positive(
        _required_number(
            qualitative_rendering, "fps", path="training.qualitative_rendering"
        ),
        path="training.qualitative_rendering.fps",
    )
    _validate_draw_style(
        qualitative_rendering["draw"], path="training.qualitative_rendering.draw"
    )
    _validate_layout_style(
        qualitative_rendering["layout"], path="training.qualitative_rendering.layout"
    )
    gan = exact_mapping(
        training["gan"],
        path="training.gan",
        required={
            "enabled",
            "target_weight",
            "warmup_epochs",
            "generator_gradient_clip_val",
            "discriminator_gradient_clip_val",
            "soft_argmax_temperature",
            "transition",
            "discriminator",
        },
    )
    exact_mapping(
        gan["transition"],
        path="training.gan.transition",
        required={"start_epoch"},
    )
    discriminator = exact_mapping(
        gan["discriminator"],
        path="training.gan.discriminator",
        required={
            "name",
            "hidden_dim",
            "num_layers",
            "num_heads",
            "ffn_dim",
            "ffn_type",
            "dropout",
            "rope_dim",
            "rope_theta",
            "max_seq_len",
            "invalid_init_std",
            "cls_init_std",
        },
    )
    for key in ("ffn_dim", "rope_dim"):
        typed(discriminator, key, int, path="training.gan.discriminator")
    _positive(
        _required_number(gan, "soft_argmax_temperature", path="training.gan"),
        path="training.gan.soft_argmax_temperature",
    )
    return training


def validate_manifest_boundary(config: DictConfig) -> None:
    """Validate the single manifest-owned evaluation authority."""
    paths = BallRuntimePaths.from_config(config)
    root = exact_mapping(
        config,
        path="configuration",
        required={"paths", "manifest_path"},
    )
    manifest_path = cast(str, typed(root, "manifest_path", str, path="configuration"))
    resolved_manifest = paths.project(manifest_path)
    if not resolved_manifest.is_file():
        raise SemanticConfigurationError(
            f"configuration.manifest_path does not name an existing file: "
            f"{resolved_manifest}."
        )


def _register() -> None:
    register_boundary_validator("ball.train", validate_training)
    register_boundary_validator("ball.visualize", validate_visualization)
    register_boundary_validator("ball.eval", validate_eval)
    register_boundary_validator("ball.evaluate_manifest", validate_manifest_boundary)
    register_boundary_validator("ball.preview", validate_preview)


_register()


__all__ = [
    "BallRuntimePaths",
    "as_mapping",
    "exact_mapping",
    "sequence",
    "typed",
    "validate_augmentation",
    "validate_data",
    "validate_model",
    "validate_training",
    "validate_visualization",
]


def research_path_resolver(project: Path, artifacts: tuple[Path, ...], outputs: tuple[Path, ...], cache: Path) -> PathResolver:
    """Resolve explicit artifact/output roots for standalone preview and analysis."""
    if not all(path.is_absolute() for path in (project, *artifacts, *outputs, cache)):
        raise ValueError("Research CLI paths must be explicit absolute paths")
    artifact_root = Path(os.path.commonpath([path.parent for path in artifacts]))
    output_root = Path(os.path.commonpath([path.parent for path in outputs]))
    return PathResolver(RuntimePathRoots(project_root=project, data_root=artifact_root, artifact_root=artifact_root,
        output_root=output_root, checkpoint_root=output_root, cache_root=cache, external_asset_root=project))
