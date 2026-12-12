"""Strict, headless automatic pipeline configuration and independent data inputs."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException

from src.tasks.court_side.hypothesis import CourtSideConfig
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.pipeline.frame_sampling import sampled_frame_indices
from src.tennis_scene.pipeline.recipes.assets import body_placement_settings
from src.tennis_scene.pipeline.recipes.registry import STANDARD_RECIPE, recipe_directory
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.utils.configuration import ConfigurationError, UnknownConfigurationKeyError
from src.utils.configuration.errors import PathContractError

_FASTHMR_OPTIONS = [
    "recipe=fasthmr",
    "+fasthmr={repository:FastHMR,assets:fasthmr,backend:pt32,feature_batch_size:2,seed:0}",
]


def _runtime(
    overrides: list[str], *, bind_inputs: bool = True
) -> PipelineRuntimeConfig:
    directory = Path(__file__).parents[3] / "src/tennis_scene/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(directory)):
        cfg = compose(config_name="pipeline", overrides=["event_detection.method=rule", *overrides])
    return PipelineRuntimeConfig.from_config(cfg, bind_inputs=bind_inputs)


def test_defaults_associate_players_and_decide_sides() -> None:
    runtime = _runtime([])
    assert runtime.camera_geometry.reference_camera is None
    assert runtime.component_sources["player_association"] == "execute"
    assert runtime.component_sources["court_side"] == "execute"
    assert runtime.court_side_evidence == "ball"
    side_settings = runtime.processing_settings["court_side"]
    assert isinstance(side_settings, dict)
    assert {"mode", "video_shared"}.isdisjoint(side_settings)
    # The method's file supplies the parameters, the pipeline the game format and the weight location.
    association = runtime.player_association
    assert association.players_per_side == 1 and association.appearance is not None
    assert runtime.association_encoder_weights == runtime.roots.checkpoint_root / "player_association/person_vit_clip_reid.pth"
    doubles = _runtime(["player_association.players_per_side=2"]).player_association
    assert doubles.players_per_side == 2 and doubles.geometry == association.geometry
    assert isinstance(runtime.court_side, CourtSideConfig)
    assert runtime.court_side.reprojection_px > 0 and runtime.court_side.min_margin > 0
    assert "blcs_association" not in runtime.enabled
    assert len(runtime.camera_ids) == 3
    people = runtime.people
    for config, relative, batch in (
        (people.detector_runtime, "tensorrt/rfdetr-l/704x704/b1", 1),
        (people.pose_runtime, "tensorrt/rtmpose-x/384x288/b1-8", 8),
    ):
        assert config.precision == "fp16" and config.batch_size == batch
        assert config.engines == (runtime.roots.checkpoint_root / relative,)
    for body, relative, batch in (
        (people.runtime.hmr2, "tensorrt/hmr2/256x256/b1-16", 16),
        (people.runtime.clip_reid, "tensorrt/clip/256x128/b1-16", 16),
        (people.runtime.gvhmr, "tensorrt/gvhmr/l2-177-2048/b1-4", 4),
    ):
        assert body.backend.precision == "fp16" and body.batch_size == batch
        assert body.backend.engines == (runtime.roots.checkpoint_root / relative,)
    assert runtime.people.pose_runtime.flip_test is True
    assert runtime.people.selection == ("rfdetr-l", "rtmpose-x")
    assert recipe_directory(Path("scene"), STANDARD_RECIPE, people_models=runtime.people.selection) == (
        Path("scene/people-models/rfdetr-l+rtmpose-x")
    )


@pytest.mark.parametrize("selectors", [
    ["people_models.detector=dino", "people_models.pose=vitpose-h"],
    ["~people_models.detector", "~people_models.pose"],
])
def test_legacy_people_settings_keep_the_same_store_path(selectors: list[str]) -> None:
    people = _runtime(selectors, bind_inputs=False).people
    assert people.selection == ("dino", "vitpose-h")
    assert people.detector_runtime.precision == people.pose_runtime.precision == "fp32"
    assert not people.detector_runtime.engines and not people.pose_runtime.engines
    assert recipe_directory(Path("scene"), STANDARD_RECIPE, people_models=people.selection) == Path("scene")


@pytest.mark.parametrize(("detector", "pose"), [
    ("rfdetr-l", "vitpose-h"), ("dino", "rtmpose-x"), ("rfdetr-l", "rtmpose-x"),
])
def test_people_model_selections_bind_their_own_backends(detector: str, pose: str) -> None:
    cfg = _runtime([
        "people_runtime=pytorch",
        f"people_models.detector={detector}", f"people_models.pose={pose}",
        "people_models.runtime.rfdetr_l.confidence=0.27", "people_models.runtime.rfdetr_l.precision=fp16",
        "people_models.runtime.rtmpose_x.backend=tensorrt", "people_models.runtime.rtmpose_x.precision=fp16",
        "people_models.runtime.rtmpose_x.engines=[tensorrt/rtmpose-x/b8]",
    ], bind_inputs=False)
    assert (cfg.people.detector, cfg.people.pose) == (detector, pose)
    assert cfg.people.detector_runtime.confidence == (0.27 if detector == "rfdetr-l" else 0.30)
    assert cfg.people.detector_runtime.precision == ("fp16" if detector == "rfdetr-l" else "fp32")
    assert cfg.people.detector_runtime.engines == ()
    assert cfg.people.pose_runtime.precision == ("fp16" if pose == "rtmpose-x" else "fp32")
    assert cfg.people.uses_tensorrt is (pose == "rtmpose-x")
    assert cfg.people.runtime.uses_tensorrt


def test_pytorch_runtime_selects_all_five_models_on_cpu() -> None:
    cfg = _runtime(["device=cpu", "people_runtime=pytorch"], bind_inputs=False)
    assert cfg.people.selection == ("rfdetr-l", "rtmpose-x")
    assert not cfg.people.uses_tensorrt and not cfg.people.runtime.uses_tensorrt
    assert cfg.people.detector_runtime.precision == cfg.people.pose_runtime.precision == "fp32"
    assert {item.backend.precision for item in (cfg.people.runtime.hmr2, cfg.people.runtime.clip_reid,
                                                cfg.people.runtime.gvhmr)} == {"fp32"}


@pytest.mark.parametrize(("overrides", "error"), [
    (["people_models.detector=ecpose"], "people_models.detector must be"),
    (["people_models.pose=rtmpose"], "people_models.pose must be"),
    (["people_models.pose=rtmpose-x", "people_models.runtime.rtmpose_x.backend=tensorrt",
      "people_models.runtime.rtmpose_x.engines=[]"], "explicit engine directories"),
    (["people_models.detector=rfdetr-l", "people_models.runtime.rfdetr_l.backend=tensorrt",
      "people_models.runtime.rfdetr_l.precision=fp16", "people_models.runtime.rfdetr_l.batch_size=2",
      "people_models.runtime.rfdetr_l.engines=[tensorrt/rf-b2]"], "one engine for each batch"),
])
def test_alternative_people_runtime_rejects_invalid_choices(overrides: list[str], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _runtime(overrides, bind_inputs=False)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_person_precision_accepts_explicit_cuda_autocast(precision: str) -> None:
    runtime = _runtime([f"people_models.runtime.{model}.precision={precision}" for model in ("dino_detector", "vitpose")])
    assert runtime.people.runtime.dino_detector.precision == precision
    assert runtime.people.runtime.vitpose.precision == precision


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (["people_models.runtime.dino_detector.precision=half"], "dino_detector.precision"),
        (["people_models.runtime.vitpose.precision=32"], "vitpose.precision"),
        (["~people_models.runtime.vitpose.precision"], "vitpose.precision"),
        (["device=cpu", "people_runtime=pytorch", "people_models.runtime.dino_detector.precision=bf16"], "DINO requires a CUDA device"),
        (["device=cpu", "people_runtime=pytorch", "people_models.runtime.vitpose.precision=fp16"], "ViTPose requires CUDA"),
    ],
)
def test_person_precision_rejects_invalid_configuration(overrides: list[str], error: str) -> None:
    with pytest.raises(ConfigurationError, match=error):
        _runtime(overrides)


@pytest.mark.parametrize("overrides,missing", [
    (["~court_side.mode"], "mode"),
    (["~court_side.video_shared"], "video_shared"),
    (["~court_side.mode", "~court_side.video_shared"], "mode"),
    (["~court_side.min_margin"], "min_margin"),
])
def test_partial_court_side_formats_are_rejected(overrides: list[str], missing: str) -> None:
    with pytest.raises(ValueError, match=rf"court_side\.{missing}\b"):
        _runtime(overrides)


@pytest.mark.parametrize(("overrides", "error"), [
    (["court_side.evidence=automatic"], "court_side.evidence"),
    (["court_side.evidence=player", "~court_side.player"], "court_side.player"),
    (["court_side.evidence=player", "court_side.player.min_margin=0"], "margin"),
])
def test_invalid_player_court_side_config_is_rejected(overrides: list[str], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _runtime(overrides)


@pytest.mark.parametrize("stage", ["ball_detection", "ball_points", "ball_triangulation"])
def test_omitted_ball_stage_rejects_individual_load(stage: str) -> None:
    with pytest.raises(ConfigurationError, match=rf"execution\.{stage}=load"):
        _runtime(["court_side.evidence=player", "ball_detection.enabled=false",
                  "ball_reconstruction.enabled=false", f"execution.{stage}=load"])


def test_player_only_configuration_allows_global_cache_load() -> None:
    runtime = _runtime(["court_side.evidence=player", "ball_detection.enabled=false",
                        "ball_reconstruction.enabled=false", "cache.source=load"])
    assert runtime.omit_ball_components and runtime.cache_source == "load"


def test_ball_evidence_retains_the_loaded_detector_and_points_chain() -> None:
    runtime = _runtime(["ball_detection.enabled=false", "ball_reconstruction.enabled=false", "execution.court_side=load",
                        "execution.ball_detection=load", "execution.ball_points=load"])
    assert not runtime.omit_ball_components
    assert all(runtime.component_sources[stage] == "load" for stage in ("court_side", "ball_detection", "ball_points"))


def test_default_sampling_covers_long_meiji_clip_and_still_refuses_truncation() -> None:
    runtime = _runtime([], bind_inputs=False)
    indices = sampled_frame_indices(2108, 60000 / 1001, max_frames=runtime.sampling_max_frames)
    assert len(indices) == 1055
    np.testing.assert_array_equal(indices[[0, 250, 251, 500, 1000, 1054]], [0, 500, 501, 999, 1998, 2106])
    boundary = sampled_frame_indices(4096, 60., max_frames=runtime.sampling_max_frames)
    assert len(boundary) == 2048 and boundary[-1] == 4094
    with pytest.raises(ReconstructionUnavailable, match="maximum"):
        sampled_frame_indices(4098, 60., max_frames=runtime.sampling_max_frames)


def test_explicit_x3d_config_changes_model_and_cache_settings() -> None:
    directory = Path(__file__).parents[3] / "src/tennis_scene/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(directory)):
        cfg = compose(config_name="pipeline_x3d_dpt", overrides=["event_detection.method=rule"])
    runtime = PipelineRuntimeConfig.from_config(cfg)
    assert runtime.ball_detection is not None
    assert runtime.ball_detection.model_type == "x3d_csn_dpt"
    assert runtime.ball_detection.score_threshold == 0.5380124449729919
    assert runtime.ball_detection.num_frames == 32
    assert runtime.ball_detection.precision == "bf16"
    assert runtime.processing_settings["ball_detection"] != _runtime([]).processing_settings["ball_detection"]


def test_missing_model_selection_fails_instead_of_guessing_checkpoint() -> None:
    with pytest.raises(ValueError, match="model_type"):
        _runtime(["~ball_detection.model_type"])


def test_default_pipeline_placement_records_gvhmr_recovery_settings() -> None:
    runtime = _runtime([])
    settings = runtime.player_placement.recorded_settings()
    assert settings == {
        "data_sigma_m": 0.1,
        "root_acceleration_sigma": 10.0,
        "yaw_acceleration_sigma": 20.0,
        "temporal_weight": 0.05,
        "min_joints": 5,
        "min_scale_pairs": 6,
        "min_scale": 0.7,
        "max_scale": 1.4,
        "max_reprojection_rms_px": 10.0,
        "reprojection_weight_sigma_px": 5.0,
        "max_nfev": 800,
        "orientation_mode": "correction_yaw",
        "orientation_weight": None,
        "solver_method": "whole",
        "window_seconds": 2.0,
        "window_overlap_seconds": 0.5,
        "window_max_nfev": 200,
        "exclude_single_outlier_view": True,
        "outlier_view_heading_window_frames": 8,
        "outlier_view_heading_max_deg": 45,
        "gvhmr_boundary_hold": "fixed_endpoint",
        "gvhmr_flip_refit_seed_deg": 90,
        "gvhmr_flip_refit_grow_deg": 90,
        "gvhmr_flip_refit_max_deg": 45,
        "gvhmr_flip_refit_sigma_deg": 10,
    }
    without_gvhmr = replace(runtime, enabled={**runtime.enabled, "gvhmr": False})
    assert body_placement_settings(without_gvhmr)["config"] == settings


def test_fasthmr_defaults_record_the_shared_placement_settings() -> None:
    runtime = _runtime(_FASTHMR_OPTIONS, bind_inputs=False)
    shared = TemporalPlacementConfig()
    assert runtime.player_placement == shared
    assert body_placement_settings(runtime)["config"] == shared.recorded_settings()


@pytest.mark.parametrize("override", [
    "exclude_single_outlier_view=true",
    "gvhmr_boundary_hold=fixed_endpoint",
    "gvhmr_flip_refit_seed_deg=null",
])
def test_fasthmr_rejects_explicit_gvhmr_placement_settings(override: str) -> None:
    field = override.split("=", 1)[0]
    with pytest.raises(ValueError, match=rf"recipe=fasthmr.*{field}"):
        _runtime([*_FASTHMR_OPTIONS, f"++player_reconstruction.placement.{override}"], bind_inputs=False)


@pytest.mark.parametrize("options", [[], _FASTHMR_OPTIONS], ids=["standard", "fasthmr"])
def test_invalid_boundary_hold_is_rejected_for_every_recipe(options: list[str]) -> None:
    with pytest.raises(ValueError, match="gvhmr_boundary_hold.*fixed_endpoint"):
        _runtime([*options, "++player_reconstruction.placement.gvhmr_boundary_hold=broken"], bind_inputs=False)


def test_flip_refit_overrides_reach_the_placement_recipe() -> None:
    angles = {
        "gvhmr_flip_refit_seed_deg": 90,
        "gvhmr_flip_refit_grow_deg": 60,
        "gvhmr_flip_refit_max_deg": 45,
        "gvhmr_flip_refit_sigma_deg": 10,
    }
    overrides = [
        f"player_reconstruction.placement.{name}={value}" for name, value in angles.items()
    ]
    runtime = _runtime(["gvhmr.enabled=false", *overrides])
    placement = body_placement_settings(runtime)["config"]
    assert {name: placement[name] for name in angles} == angles


def test_placement_override_is_typed_and_part_of_cache_settings() -> None:
    prefix = "player_reconstruction.placement"
    value = _runtime([f"{prefix}.temporal_weight=0.2", f"~{prefix}.orientation_mode"])
    assert value.player_placement.temporal_weight == 0.2
    assert (
        cast(dict[str, Any], value.processing_settings["player_reconstruction"])[
            "placement"
        ]["temporal_weight"]
        == 0.2
    )
    assert value.player_placement.resolved_orientation_weight == 0.2


def test_placement_comparison_overrides_reach_component_settings() -> None:
    prefix = "player_reconstruction.placement"
    runtime = _runtime([
        f"{prefix}.orientation_mode=off",
        f"{prefix}.solver_method=window_then_whole",
        f"{prefix}.max_nfev=200",
        f"{prefix}.window_overlap_seconds=0.25",
        f"{prefix}.gvhmr_boundary_hold=false",
    ])
    assert runtime.player_placement.resolved_orientation_weight == 0
    assert runtime.player_placement.temporal_weight == 0.05
    settings = cast(dict[str, Any], runtime.processing_settings["player_reconstruction"])["placement"]
    assert settings["orientation_mode"] == "off"
    assert settings["solver_method"] == "window_then_whole"
    assert settings["max_nfev"] == 200
    assert settings["window_overlap_seconds"] == 0.25
    assert settings["window_max_nfev"] == 200
    assert settings["gvhmr_boundary_hold"] is False


@pytest.mark.parametrize(("overrides", "field"), [
    (["orientation_mode=other"], "orientation_mode"),
    (["orientation_mode=off", "orientation_weight=0.001"], "orientation_weight"),
    (["orientation_weight=0"], "orientation_weight"),
    (["solver_method=other"], "solver_method"),
    (["window_overlap_seconds=2"], "window_overlap_seconds"),
])
def test_placement_rejects_invalid_comparison_settings(overrides: list[str], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        _runtime([f"player_reconstruction.placement.{override}" for override in overrides])


def test_court_methods_and_paint_measurements_change_cache_identity() -> None:
    baseline = _runtime([])
    assert baseline.court_kp.postprocess.support_method == "legacy"
    assert baseline.court_kp.region_search.acceptance_method == "legacy"
    assert baseline.court_kp.region_search.refinement_method == "model"
    for overrides in (
        ["court_kp.region_search.acceptance_method=quality"],
        ["court_kp.region_search.acceptance_method=quality", "court_kp.region_search.refinement_method=rgb_paint"],
        ["court_kp.postprocess.support_method=candidate_subsets"],
        ["court_kp.postprocess.support_method=fixed_subsets"],
        ["court_kp.postprocess.max_support_candidates=4"],
        ["court_kp.region_search.paint.radius_px=40.0"],
        ["court_kp.region_search.min_inliers=9"],
    ):
        changed = _runtime(overrides)
        assert changed.processing_settings["court_kp"] != baseline.processing_settings["court_kp"]
    with pytest.raises(ValueError, match="requires acceptance_method=quality"):
        _runtime(["court_kp.region_search.refinement_method=rgb_paint"])
    with pytest.raises(ValueError, match="paint extraction version"):
        _runtime(["court_kp.region_search.paint.version=paired_edges_v1"])
    with pytest.raises(ValueError, match="support_method"):
        _runtime(["court_kp.postprocess.support_method=adaptive"])
    with pytest.raises(ValueError, match="refinement_method"):
        _runtime(["court_kp.region_search.refinement_method=automatic"])


@pytest.mark.parametrize(
    "override",
    [
        "temporal_weight=-1",
        "data_sigma_m=.nan",
        "min_scale=2",
        "max_nfev=0",
        "min_joints=18",
    ],
)
def test_invalid_placement_is_rejected_before_model_loading(override: str) -> None:
    with pytest.raises(ValueError):
        _runtime([f"player_reconstruction.placement.{override}"])


def test_unknown_placement_parameter_is_rejected() -> None:
    with pytest.raises(ValueError):
        _runtime(["+player_reconstruction.placement.body_pose_weight=1"])


def test_stage_only_composition_does_not_bind_dummy_video_inputs() -> None:
    runtime = _runtime(
        [
            "camera_ids=[unused,unused]",
            "video_paths=[]",
            "camera_geometry.reference_camera=actual_camera",
        ],
        bind_inputs=False,
    )
    assert runtime.camera_ids == () and runtime.video_paths == ()
    assert runtime.camera_geometry.reference_camera == "actual_camera"


def test_pipeline_outputs_and_stage_cache_use_their_declared_roots(
    tmp_path: Path,
) -> None:
    runtime = _runtime(
        [
            f"paths.output_root={tmp_path / 'runs'}",
            f"paths.artifact_root={tmp_path / 'stage-artifacts'}",
            "output_directory=tennis_scene/generate/integration/s42",
            "output_name=clip",
        ]
    )
    relative = Path("tennis_scene/generate/integration/s42")
    assert runtime.output_path == tmp_path / "runs" / relative / "people-models/rfdetr-l+rtmpose-x/clip.npz"
    # The component cache is shared across runs, so resume can find earlier artifacts.
    assert runtime.cache_directory == tmp_path / "stage-artifacts" / "tennis_scene/cache/pipeline"


@pytest.mark.parametrize("fragment", ["../escape", "/tmp/escape", "outputs/repeated"])
def test_output_paths_cannot_escape_authority(fragment: str) -> None:
    with pytest.raises(PathContractError):
        _runtime([f"output_directory={fragment}"])


@pytest.mark.parametrize(
    "overrides",
    [
        ["video_paths=[a.mp4,b.mp4]", "camera_ids=[a,b]"],
        ["camera_ids=[a,a,c]"],
        ["person_observations.enabled=false"],
        ["people_models.runtime.static_cam=false"],
        ["cache.source=load", "cache.overwrite=true"],
    ],
)
def test_invalid_inputs_or_dependency_choices_fail_before_models(
    overrides: list[str],
) -> None:
    with pytest.raises(ValueError):
        _runtime(overrides)


@pytest.mark.parametrize("prefix", ["", "+"])
@pytest.mark.parametrize("override", [
    "people_models.yolo_checkpoint=retired.pt",
    "people_models.runtime.tracking.yolo_confidence=0.5",
])
def test_removed_detector_settings_are_rejected(prefix: str, override: str) -> None:
    """Removed YOLO keys must fail even when added to an old config."""
    error = UnknownConfigurationKeyError if prefix else ConfigCompositionException
    with pytest.raises(error, match=override.split("=")[0].rsplit(".", 1)[-1]):
        _runtime([prefix + override], bind_inputs=False)


def test_custom_dino_checkpoint_requires_the_dino_detector() -> None:
    with pytest.raises(ConfigurationError, match="people_models.detector=dino"):
        _runtime(
            ["people_models.dino_checkpoint=player_detection/chat-player-v1-e8-best-pr937.pth"],
            bind_inputs=False,
        )


def test_explicit_dino_uses_coco_source_unless_the_checkpoint_is_overridden() -> None:
    selector = "people_models.detector=dino"
    runtime = _runtime([selector])
    assert runtime.people.detector == "dino"
    assert runtime.people.dino_checkpoint == (
        runtime.roots.checkpoint_root / "dino/checkpoint0029_4scale_swin.pth"
    )
    legacy = _runtime([selector, "people_models.dino_checkpoint=player_detection/chat-player-v1-e8-best-pr937.pth"])
    assert legacy.people.dino_checkpoint == (
        legacy.roots.checkpoint_root / "player_detection/chat-player-v1-e8-best-pr937.pth"
    )
    assert legacy.people.runtime.dino_detector == runtime.people.runtime.dino_detector

    assert runtime.people.runtime.dino_detector.confidence == .30
    assert runtime.people.runtime.dino_detector.short_side == 800
    assert runtime.people.runtime.dino_detector.max_long_side == 1333


def test_ball_detection_is_used_without_refiner_assets() -> None:
    current = _runtime([])
    assert current.ball_detection is not None
    assert current.ball_detection.checkpoint.name == "i935-mixed-ft-s42-epoch09.ckpt"
    assert current.ball_detection.overlap_aggregation == "nearest_window_centre_then_earlier_start"
    assert "ball_refiner_2d" not in current.component_sources
    assert not hasattr(current, "ball_refiner")


def test_retired_refiner_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="ball_refiner"):
        _runtime(["+ball_refiner.path=old"])


@pytest.mark.parametrize("suffix", ["", ".ja", ".zh-CN"])
def test_documented_cpu_ball_only_options_compose(suffix: str) -> None:
    root = Path(__file__).parents[3] / "src/tennis_scene/pipeline/direct_annotation"
    options = next(
        line.split("`")[1].split()
        for line in (root / f"README{suffix}.md").read_text().splitlines()
        if line.startswith("`device=cpu ")
    )
    runtime = _runtime(options, bind_inputs=False)
    assert runtime.device == "cpu"
    assert not runtime.people.runtime.uses_tensorrt
    assert not any(runtime.enabled[name] for name in ("person_observations", "player_reconstruction", "gvhmr"))


def test_documented_default_people_engine_examples_match_the_pipeline() -> None:
    docs = Path(__file__).parents[3] / "src/tennis_scene/pipeline/README.md"
    example = next(
        yaml.safe_load(block.split("```", 1)[0])
        for block in docs.read_text().split("```yaml")[1:]
        if block.startswith("\npeople_models:\n  detector: rfdetr-l")
    )
    runtime = _runtime([], bind_inputs=False)
    for name, model in (("rfdetr_l", runtime.people.detector_runtime), ("rtmpose_x", runtime.people.pose_runtime)):
        settings = example["people_models"]["runtime"][name]
        assert settings["batch_size"] == model.batch_size and settings["precision"] == model.precision
        assert settings["engines"] == [p.relative_to(runtime.roots.checkpoint_root).as_posix() for p in model.engines]


def test_cpu_pipeline_preflight_composes_its_frozen_pytorch_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.benchmarks import pipeline_preflight

    manifest = SimpleNamespace(
        media_path=lambda camera: tmp_path / "data" / f"{camera}.mp4",
        camera_ids=("cam0", "cam1", "cam2"),
    )
    monkeypatch.setattr(pipeline_preflight.ClipManifest, "load", lambda _: manifest)
    config = pipeline_preflight.compose_config(tmp_path, tmp_path / "report", tmp_path / "clip", "cpu")
    runtime = PipelineRuntimeConfig.from_config(config, bind_inputs=True)
    pipeline_preflight.check_full_recipe(runtime)
    assert runtime.people.selection == ("dino", "vitpose-h")
    assert not runtime.people.runtime.uses_tensorrt


def test_cpu_ball_qualification_cli_binds_a_ball_only_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from tests.benchmarks.ball_detection import detection_evidence

    report = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", [
        "detection_evidence", "--repo", str(tmp_path), "--report", str(report),
        "--clip", str(tmp_path / "clip"), "--device", "cpu",
    ])
    manifest = SimpleNamespace(camera_ids=(), clip_id="test/clip")
    seen = []

    def qualify(runtime, _source, _report, **_kwargs):
        assert not runtime.people.runtime.uses_tensorrt
        assert not runtime.enabled["person_observations"]
        assert not runtime.enabled["gvhmr"]
        assert runtime.ball_detection is not None
        seen.append(runtime.device)
        return {"status": "fixture"}

    monkeypatch.setattr(detection_evidence.ClipManifest, "load", lambda _: manifest)
    monkeypatch.setattr(detection_evidence, "build_clip_source", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(detection_evidence, "qualify", qualify)
    detection_evidence.main()
    assert seen == ["cpu"]
