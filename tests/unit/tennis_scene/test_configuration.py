"""Tests for the strict tennis-scene runtime configuration boundaries."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from src.tasks.player_association.association.config import (
    DEFAULT_CONFIG,
    LEGACY_CONFIG,
    load_association_config,
)
from src.tennis_scene.configuration.human_annotation import (
    parse_human_annotation_config,
)
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.configuration.visualization import (
    parse_visualization_config,
    parse_visualize_tasks_config,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.assets import standard_model_components
from src.utils.configuration import (
    UnknownConfigurationKeyError,
)
from src.utils.paths import PROJECT_ROOT

_TENNIS_SCENE_CONFIG_DIR = (PROJECT_ROOT / "src/tennis_scene/configs").resolve()


@contextmanager
def _composed(config_name: str, overrides: list[str]) -> Iterator[DictConfig]:
    with initialize_config_dir(
        config_dir=str(_TENNIS_SCENE_CONFIG_DIR), version_base="1.3"
    ):
        yield compose(config_name=config_name, overrides=overrides)


def _pipeline_config(root: Path, *overrides: str) -> DictConfig:
    """Compose the shipped pipeline config with a temporary project root.

    Project-owned association configs are read while the
    runtime config is built, so the temporary root receives the shipped copies.
    """
    for source in (
        DEFAULT_CONFIG, LEGACY_CONFIG,
    ):
        target = root / source.relative_to(PROJECT_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    with _composed(
        "pipeline",
        [
            f"paths.project_root={root.resolve()}",
            "event_detection.method=rule",
            *overrides,
        ],
    ) as config:
        return config


@pytest.mark.parametrize("override", ["~event_detection.method", "event_detection.method=null", "event_detection.method=unknown"])
def test_event_detection_requires_an_explicit_supported_method(tmp_path: Path, override: str) -> None:
    with pytest.raises(ValueError, match="event_detection.method"):
        PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path, override), bind_inputs=False)


def test_annotation_requires_a_match_directory(tmp_path: Path) -> None:
    config = _pipeline_config(tmp_path, "event_detection.method=annotation")
    with pytest.raises(ValueError, match="match_directory"):
        PipelineRuntimeConfig.from_config(config, bind_inputs=False)


@pytest.mark.parametrize("key", ["checkpoint_sha256", "fps_tolerance"])
def test_refiner_requires_a_checkpoint_pin_and_fps_tolerance(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError, match=key):
        PipelineRuntimeConfig.from_config(_pipeline_config(
            tmp_path, "event_detection.method=refiner", "event_detection.checkpoint=refiner.ckpt",
            "event_detection.checkpoint_sha256=" + "a" * 64, "event_detection.fps_tolerance=0.06",
            f"event_detection.{key}=null",
        ), bind_inputs=False)


def _visualize_tasks_config(root: Path, *overrides: str) -> DictConfig:
    """Compose the shipped per-task visualization config."""
    with _composed(
        "visualize_tasks",
        [f"paths.project_root={root.resolve()}", *overrides],
    ) as config:
        return config


def _human_annotation_config(root: Path) -> dict[str, object]:
    source = root / "data/tennis_multiview/matches/match_001/raw"
    source.mkdir(parents=True, exist_ok=True)
    (source / "cam0.mp4").touch()
    (source / "cam1.mp4").touch()
    return {
        "paths": {
            "project_root": str(root.resolve()),
            "data_root": "data",
            "checkpoint_root": "ckpt",
            "artifact_root": "outputs",
            "output_root": "outputs",
            "cache_root": ".cache",
            "external_asset_root": "third_party",
        },
        "match_id": "match_001",
        "gui": {
            "canvas_width": 1600,
            "tile_width": 640,
            "cache_frames": 96,
            "seek_grab_threshold": 24,
            "window_name": "Tennis Human Annotation",
            "zoom_step": 1.5,
            "port": 8765,
        },
        "audio_sync": {
            "sample_rate": 8000,
            "envelope_rate": 100.0,
            "max_seconds": None,
        },
        "export": {
            "fps": None,
            "width": None,
            "height": None,
            "crf": 17,
            "overwrite": False,
        },
    }


def test_human_annotation_config_resolves_each_path_from_its_declared_root(
    tmp_path: Path,
) -> None:
    runtime = parse_human_annotation_config(OmegaConf.create(_human_annotation_config(tmp_path)))

    assert runtime.export.layout.root == tmp_path / "data/tennis_multiview/matches/match_001"
    assert runtime.video_paths == (
        (tmp_path / "data/tennis_multiview/matches/match_001/raw/cam0.mp4").resolve(),
        (tmp_path / "data/tennis_multiview/matches/match_001/raw/cam1.mp4").resolve(),
    )
    assert runtime.camera_ids == ("cam0", "cam1")
    assert runtime.export.layout.match_id == "match_001"
    assert runtime.audio_cache_dir == tmp_path / ".cache/human_annotation/match_001"


@pytest.mark.parametrize(
    "former_key",
    [
        "source_directory",
        "dataset_root",
        "project_path",
        "recording_id",
        "video_paths",
        "camera_ids",
    ],
)
def test_human_annotation_config_rejects_removed_path_aliases(
    tmp_path: Path,
    former_key: str,
) -> None:
    config = _human_annotation_config(tmp_path)
    config[former_key] = "legacy"

    with pytest.raises(
        UnknownConfigurationKeyError,
        match=rf"tennis_scene\.human_annotation\.{former_key}",
    ):
        parse_human_annotation_config(OmegaConf.create(config))


def test_human_annotation_leaves_the_choice_of_a_port_to_the_server(
    tmp_path: Path,
) -> None:
    config = _human_annotation_config(tmp_path)
    gui = config["gui"]
    assert isinstance(gui, dict)
    gui["port"] = None
    runtime = parse_human_annotation_config(OmegaConf.create(config))
    assert runtime.gui.port is None


@pytest.mark.parametrize("port", [0, 65536, -1])
def test_human_annotation_rejects_invalid_port(tmp_path: Path, port: int) -> None:
    config = _human_annotation_config(tmp_path)
    gui = config["gui"]
    assert isinstance(gui, dict)
    gui["port"] = port
    with pytest.raises(ValueError, match="gui.port"):
        parse_human_annotation_config(OmegaConf.create(config))


@pytest.mark.parametrize("override", [
    "ball_detection.candidates.max_candidates=0",
    "ball_detection.candidates.nms_kernel=4",
    "ball_detection.candidates.patch_size=-1",
])
def test_invalid_ball_candidate_config_fails_before_inference(tmp_path: Path, override: str) -> None:
    with pytest.raises(ValueError):
        PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path, override))


def test_automatic_pipeline_defaults(tmp_path: Path) -> None:
    runtime = PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path))
    assert runtime.camera_geometry.reference_camera is None
    assert runtime.people.runtime.static_cam
    assert runtime.enabled["player_reconstruction"] and "blcs_association" not in runtime.enabled


@pytest.mark.parametrize("setting,value", [
    ("region_search.max_projection_std_ratio", 0.004),
    ("postprocess.boundary_margin_cells", 2.0),
])
def test_court_quality_settings_change_cache_identity(tmp_path: Path, setting: str, value: float) -> None:
    config = _pipeline_config(tmp_path)
    before = PipelineRuntimeConfig.from_config(config, bind_inputs=False)
    OmegaConf.update(config, f"court_kp.{setting}", value)
    after = PipelineRuntimeConfig.from_config(config, bind_inputs=False)
    # standard_definition passes this entire document to the court component.
    # The generic component-store test covers descendant invalidation.
    assert document_digest(before.processing_settings["court_kp"]) != document_digest(after.processing_settings["court_kp"])
    group, field = setting.split(".")
    assert getattr(getattr(after.court_kp, group), field) == value


@pytest.mark.parametrize("key,value,invalid", [("min_inliers", 9, 3), ("inlier_distance_ratio", 0.01, 1.0)])
def test_legacy_court_acceptance_keys_accept_overrides_and_validate_ranges(
    tmp_path: Path, key: str, value: float, invalid: float,
) -> None:
    before = PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path), bind_inputs=False)
    after = PipelineRuntimeConfig.from_config(
        _pipeline_config(tmp_path, f"court_kp.region_search.{key}={value}"), bind_inputs=False,
    )
    assert after.court_kp.region_search.acceptance_method == "legacy"
    assert getattr(after.court_kp.region_search, key) == value
    assert document_digest(before.processing_settings["court_kp"]) != document_digest(after.processing_settings["court_kp"])
    with pytest.raises(ValueError, match=key):
        PipelineRuntimeConfig.from_config(
            _pipeline_config(tmp_path, f"court_kp.region_search.{key}={invalid}"), bind_inputs=False,
        )


@pytest.mark.parametrize("override", ["+ball_confidence=legacy.yaml", "+player_motion.source=plcs", "+court_reference.view_half_turns=[false,false,true]", "+player_association.mode=manual_ui", "+association.min_player_probability=0.5", "+plcs_reid.checkpoint=plcs/player-reid-v2.ckpt"])
def test_automatic_pipeline_rejects_removed_manual_and_3d_settings(tmp_path: Path, override: str) -> None:
    with pytest.raises(UnknownConfigurationKeyError):
        PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path, override))


@pytest.mark.parametrize("override", ["frame_sampling.max_frames=0", "camera_geometry.side_max_cost=-1", "person_observations.sideline_margin_m=-1",
                                      "person_observations.max_tracks_per_camera=0"])
def test_automatic_pipeline_rejects_invalid_operating_thresholds(tmp_path: Path, override: str) -> None:
    with pytest.raises(ValueError):
        PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path, override))


def test_visualize_tasks_defaults_to_automatic_reconstruction(
    tmp_path: Path,
) -> None:
    runtime = parse_visualize_tasks_config(_visualize_tasks_config(
        tmp_path, "scene_path=review/scene.json", "video_paths=[match/clips/clip_000/media/cam0.mp4]",
    ))

    assert "player_reconstruction" in runtime.tasks
    assert "ball_reconstruction" in runtime.tasks
    assert runtime.scene_path == tmp_path / "outputs/review/scene.json"
    assert runtime.video_paths == (tmp_path / "data/match/clips/clip_000/media/cam0.mp4",)


def test_visualization_requires_an_explicit_input(tmp_path: Path) -> None:
    with _composed("visualization", [f"paths.project_root={tmp_path}"]) as config:
        with pytest.raises(ValueError, match="input must be specified"):
            parse_visualization_config(config)
        config.input = "review/scene.json"
        assert parse_visualization_config(config).input_path == tmp_path / "outputs/review/scene.json"


@pytest.mark.parametrize(("missing", "override"), [
    ("scene_path", "video_paths=[clip/media/cam0.mp4]"),
    ("video_paths", "scene_path=review/scene.json"),
])
def test_visualize_tasks_requires_each_input(tmp_path: Path, missing: str, override: str) -> None:
    with pytest.raises(ValueError, match=f"{missing} must be specified"):
        parse_visualize_tasks_config(_visualize_tasks_config(tmp_path, override))


def test_default_person_capacity_covers_doubles_with_buffer(tmp_path: Path) -> None:
    runtime = PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path), bind_inputs=False)
    assert runtime.max_tracks_per_camera == 6


@pytest.mark.parametrize("players_per_side", [1, 2])
def test_standard_selector_uses_doubles_width_for_both_player_counts(tmp_path: Path, players_per_side: int) -> None:
    runtime = PipelineRuntimeConfig.from_config(_pipeline_config(
        tmp_path, f"player_association.players_per_side={players_per_side}",
        "people_runtime=pytorch", "people_models.pose=vitpose-h",
    ), bind_inputs=False)
    selector = standard_model_components(runtime, ("cam0",))["player_selection"]
    assert selector.config.core_half_width_m == 5.485
    assert selector.config.baseline_limit_m == 16.885
    assert selector.config.min_presence_fraction == .25
    assert runtime.player_association.players_per_side == players_per_side


def test_pipeline_rejects_obsolete_opt_in_selection_settings(tmp_path: Path) -> None:
    cfg = _pipeline_config(tmp_path, "+person_observations.selection={match_format:singles,min_presence_fraction:0.25}")
    with pytest.raises(UnknownConfigurationKeyError, match="selection"):
        PipelineRuntimeConfig.from_config(cfg, bind_inputs=False)


def test_pipeline_and_task_default_use_fitted_association(tmp_path: Path) -> None:
    runtime = PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path), bind_inputs=False)
    fitted = load_association_config(players_per_side=1)
    assert runtime.player_association == fitted
    assert fitted.geometry.sigma_m == 0.7381677290433
    assert fitted.appearance is not None
    assert fitted.appearance.slope == 36.70286491794044
    assert fitted.appearance.center == 0.8298172161822686
    assert (fitted.min_margin, fitted.max_runner_up_ratio) == (1.0, 0.5)


def test_legacy_association_is_available_only_through_comparison_api(tmp_path: Path) -> None:
    override = f"+player_association.config={LEGACY_CONFIG.relative_to(PROJECT_ROOT)}"
    with pytest.raises(UnknownConfigurationKeyError, match="config"):
        PipelineRuntimeConfig.from_config(_pipeline_config(tmp_path, override), bind_inputs=False)
    legacy = load_association_config(LEGACY_CONFIG, players_per_side=1)
    assert legacy.geometry.sigma_m == 1.05
    assert legacy.appearance is not None
    assert (legacy.appearance.slope, legacy.appearance.center) == (62.7, 0.847)
    assert legacy != load_association_config(players_per_side=1)


def test_missing_fitted_config_does_not_load_available_legacy(tmp_path: Path) -> None:
    config = _pipeline_config(tmp_path)
    (tmp_path / DEFAULT_CONFIG.relative_to(PROJECT_ROOT)).unlink()
    assert (tmp_path / LEGACY_CONFIG.relative_to(PROJECT_ROOT)).is_file()
    with pytest.raises(FileNotFoundError):
        PipelineRuntimeConfig.from_config(config, bind_inputs=False)
