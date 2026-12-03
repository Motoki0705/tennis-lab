"""Runtime configuration for reconstruction and video batch execution."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast, get_type_hints

from omegaconf import DictConfig, OmegaConf

from src.submodules.configuration import (
    SMPL_ASSET_SCHEMA,
    SUBMODULE_RUNTIME_SCHEMA,
    SmplAssetPaths,
    SubmoduleRuntimeConfig,
)
from src.submodules.models.ecpose.runtime import ECPoseConfig
from src.submodules.models.fasthmr.assets import FastHMRConfig
from src.tasks.ball_detection.inference.trajectory_gate import TrajectoryGateConfig
from src.tasks.ball_detection.model_io.contracts import BallCandidateConfig
from src.tasks.court_detection.geometry.hybrid_homography import HybridHomographyConfig
from src.tasks.court_detection.inference.regions import CourtRegionSearchConfig
from src.tasks.court_side.hypothesis import (
    CourtSideConfig,
    EvidenceKind,
    PlayerCourtSideConfig,
    SideConfig,
    evidence_kind,
)
from src.tasks.person_tracking.features import FeatureConfig
from src.tasks.person_tracking.sequence import TrackingConfig
from src.tasks.player_association.appearance.encoders import encoder_weights
from src.tasks.player_association.association.associate import AssociationConfig
from src.tasks.player_association.association.config import (
    DEFAULT_CONFIG as DEFAULT_ASSOCIATION_CONFIG,
)
from src.tasks.player_association.association.config import load_association_config
from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.configuration.common import (
    PATHS_SCHEMA,
    _mapping,
    _plain,
    _positive,
    _roots,
    _sequence,
    _single_component,
    _unit_interval,
)
from src.tennis_scene.configuration.dataset import (
    _GENERATE_SCHEMA,
    GenerateDatasetRuntimeConfig,
    _generate_dataset_runtime,
)
from src.tennis_scene.motion_alignment.configuration import (
    GVHMR_PLACEMENT_FIELDS,
    PLACEMENT_SCHEMA,
)
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionConfig
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsConfig
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    BallPointsMethod,
)
from src.tennis_scene.pipeline.components.ball.selection.tracklet_dp import (
    TrackletDPConfig,
)
from src.tennis_scene.pipeline.components.ball.selection.wasb import WasbConfig
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CameraGeometryConfig,
)
from src.tennis_scene.pipeline.components.court.court_kp import (
    CourtKPConfig,
)
from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
    EventDetectionConfig,
)
from src.tennis_scene.pipeline.contracts import STANDARD_COMPONENTS
from src.tennis_scene.pipeline.direct_annotation import DirectAnnotationConfig
from src.tennis_scene.pipeline.orchestration.feature_flags import (
    OPTIONAL_FEATURES,
    validate_requested_features,
)
from src.tennis_scene.pipeline.provenance.video_artifact import VideoArtifactConfig
from src.tennis_scene.pipeline.recipes.registry import (
    ECPOSE_RECIPE,
    FASTHMR_RECIPE,
    STANDARD_RECIPE,
    RecipeName,
    parse_recipe,
    recipe_directory,
)
from src.tennis_scene.pipeline.runtime.batching import BatchConfig, BatchSizes
from src.tennis_scene.pipeline.runtime.model_assets import (
    PeopleModelConfig,
    people_model_names,
)
from src.tennis_scene.pipeline.video_court.diagnostics import DriftReference
from src.tennis_scene.pipeline.video_court.policy import validate_unobservable_policy
from src.tennis_scene.player_identity.linking_config import (
    LINKING_SCHEMA,
    PlayerIdentityLinkingConfig,
)
from src.utils.configuration import (
    ConfigField,
    MissingConfigurationKeyError,
    PathResolver,
    PathRole,
    RuntimePathRoots,
    SemanticConfigurationError,
    StrictConfigSchema,
)
from src.utils.configuration.sequences import parse_hw
from src.utils.geometry.temporal_smoothing import TemporalSmoothingConfig
from src.utils.paths import PROJECT_ROOT


def _check_court_side_mode_fields(side: Mapping[str, object]) -> None:
    if ("mode" in side) != ("video_shared" in side):
        missing = "video_shared" if "mode" in side else "mode"
        raise MissingConfigurationKeyError(f"Missing court_side.{missing}: mode and video_shared must be supplied together")


_POSTPROCESS_SCHEMA = StrictConfigSchema(
    name="tennis_scene.court_kp.postprocess",
    fields={
        field.name: ConfigField.of(
            type(getattr(HybridHomographyConfig(), field.name))
        )
        for field in fields(HybridHomographyConfig)
    },
)

_PAINT_SCHEMA = StrictConfigSchema(
    name="tennis_scene.court_kp.region_search.paint",
    fields={field.name: ConfigField.of(type(getattr(CourtRegionSearchConfig().paint, field.name)))
            for field in fields(type(CourtRegionSearchConfig().paint))},
)

_COURT_REGION_SCHEMA = StrictConfigSchema(
    name="tennis_scene.court_kp.region_search",
    fields={
        field.name: (ConfigField.mapping(_PAINT_SCHEMA) if field.name == "paint" else
                     ConfigField.of(type(getattr(CourtRegionSearchConfig(), field.name))))
        for field in fields(CourtRegionSearchConfig)
    },
)

_ACQUISITION_FIELDS = {name: ConfigField.of(str, type(None)) for name in ("action", "directory", "request", "request_sha256", "artifact_digest")}

_SHARED_FIELDS = {**_ACQUISITION_FIELDS, "rebuild": ConfigField.of(bool), "unobservable_policy": ConfigField.of(str)}

_COURT_SCHEMA = StrictConfigSchema(
    name="tennis_scene.court_kp",
    fields={"checkpoint": ConfigField.of(str), "subpixel_refine": ConfigField.of(bool), "mode": ConfigField.of(str),
            "video_shared": ConfigField.mapping(StrictConfigSchema(name="tennis_scene.court_kp.video_shared", fields={
                **_SHARED_FIELDS,
                **{name: ConfigField.of(str, type(None)) for name in ('dataset_id', 'video_id', 'drift_directory', 'drift_digest')}})),
            "postprocess": ConfigField.mapping(_POSTPROCESS_SCHEMA),
            "region_search": ConfigField.mapping(_COURT_REGION_SCHEMA)},
)

_PEOPLE_MODELS_SCHEMA = StrictConfigSchema(
    name="tennis_scene.people_models",
    fields={
        **{name: ConfigField.of(str) for name in ("gvhmr_checkpoint", "dino_checkpoint", "dino_repository", "vitpose_checkpoint", "hmr2_checkpoint", "body_models_dir")},
        **{name: ConfigField.of(str, required=False) for name in ("detector", "pose", "rfdetr_checkpoint", "rtmpose_checkpoint")},
        "smpl_assets": ConfigField.mapping(SMPL_ASSET_SCHEMA),
        "runtime": ConfigField.mapping(SUBMODULE_RUNTIME_SCHEMA),
        "merge_duplicate_person_boxes": ConfigField.of(bool),
    },
)

_TRAJECTORY_SCHEMA = StrictConfigSchema(
    name="tennis_scene.ball_detection.trajectory_gate",
    fields={
        "enabled": ConfigField.of(bool),
        "max_residual_px": ConfigField.of(float, int),
        "k_support": ConfigField.of(int),
        "max_support_gap": ConfigField.of(int),
        "max_passes": ConfigField.of(int),
    },
)

_BALL_CANDIDATE_SCHEMA = StrictConfigSchema(
    name="tennis_scene.ball_detection.candidates",
    fields={name: ConfigField.of(int) for name in ("max_candidates", "nms_kernel", "patch_size")},
)

_BALL_SCHEMA = StrictConfigSchema(
    name="tennis_scene.ball_detection",
    fields={
        "enabled": ConfigField.of(bool),
        "method": ConfigField.of(str),
        "model_type": ConfigField.of(str),
        "input_channels": ConfigField.of(int),
        "num_frames": ConfigField.of(int),
        "precision": ConfigField.of(str),
        "compile_mode": ConfigField.of(str),
        "checkpoint": ConfigField.of(str, type(None)),
        "batch_size": ConfigField.of(int),
        "image_size": ConfigField.sequence(ConfigField.of(int)),
        "normalize_imagenet": ConfigField.of(bool),
        "score_threshold": ConfigField.of(float),
        "subpixel_refine": ConfigField.of(bool),
        "checkpoint_strict": ConfigField.of(bool),
        "checkpoint_weights_only": ConfigField.of(bool),
        "prefetch_batches": ConfigField.of(int),
        "window_stride": ConfigField.of(int, type(None)),
        "tail_policy": ConfigField.of(str),
        "overlap_aggregation": ConfigField.of(str),
        "pin_memory": ConfigField.of(bool),
        "trajectory_gate": ConfigField.mapping(_TRAJECTORY_SCHEMA),
        "candidates": ConfigField.mapping(_BALL_CANDIDATE_SCHEMA),
    },
)

_FLAG_SCHEMA = StrictConfigSchema(name="tennis_scene.stage", fields={"enabled": ConfigField.of(bool)})

_BALL_POINTS_SCHEMA = StrictConfigSchema(name="tennis_scene.ball_points", fields={
    "method": ConfigField.of(str),
    "max_candidates": ConfigField.of(int),
    "wasb": ConfigField.mapping(StrictConfigSchema(name="tennis_scene.ball_points.wasb", fields={
        name: ConfigField.of(float, int) if kind is float else ConfigField.of(kind)
        for name, kind in get_type_hints(WasbConfig).items()
    })),
    "tracklet_dp": ConfigField.mapping(StrictConfigSchema(name="tennis_scene.ball_points.tracklet_dp", fields={
        name: ConfigField.of(float, int) if kind is float else ConfigField.of(kind)
        for name, kind in get_type_hints(TrackletDPConfig).items()
    })),
})

_BALL_SMOOTHING_SCHEMA = StrictConfigSchema(name="tennis_scene.ball_smoothing", fields={
    field.name: ConfigField.of(type(getattr(TemporalSmoothingConfig(), field.name)))
    for field in fields(TemporalSmoothingConfig)
})

_PERSON_OBSERVATION_SCHEMA = StrictConfigSchema(name="tennis_scene.person_observations", fields={
    "enabled": ConfigField.of(bool), "visibility_threshold": ConfigField.of(float, int),
    "sideline_margin_m": ConfigField.of(float, int), "baseline_margin_m": ConfigField.of(float, int),
    "max_tracks_per_camera": ConfigField.of(int),
})

_FRAME_SAMPLING_SCHEMA = StrictConfigSchema(name="tennis_scene.frame_sampling", fields={"max_frames": ConfigField.of(int)})

_GEOMETRY_SCHEMA = StrictConfigSchema(name="tennis_scene.camera_geometry", fields={
    "reference_camera": ConfigField.of(str, type(None)), "calibration_error_ratio": ConfigField.of(float, int),
    "side_min_frames": ConfigField.of(int), "side_max_cost": ConfigField.of(float, int),
    "side_min_support": ConfigField.of(float, int),
})

_PLAYER_COURT_SIDE_SCHEMA = StrictConfigSchema(name="tennis_scene.court_side.player", fields={
    field.name: ConfigField.of(int) if field.name == "min_frames" else ConfigField.of(float, int)
    for field in fields(PlayerCourtSideConfig)
})

_COURT_SIDE_SCHEMA = StrictConfigSchema(name="tennis_scene.court_side", semantic_checks=(_check_court_side_mode_fields,), fields={
    "mode": ConfigField.of(str, required=False),
    "evidence": ConfigField.of(str, required=False),
    "player": ConfigField.mapping(_PLAYER_COURT_SIDE_SCHEMA, required=False),
    "video_shared": ConfigField.mapping(StrictConfigSchema(name="tennis_scene.court_side.video_shared", fields=_SHARED_FIELDS), required=False),
    "reprojection_px": ConfigField.of(float, int), "min_motion_px": ConfigField.of(float, int), "min_frames": ConfigField.of(int),
    "max_cost": ConfigField.of(float, int),
    "min_support": ConfigField.of(float, int), "min_margin": ConfigField.of(float, int),
})

_PLAYER_ASSOCIATION_SCHEMA = StrictConfigSchema(name="tennis_scene.player_association", fields={
    "players_per_side": ConfigField.of(int),
    "reuse_clip_embeddings": ConfigField.of(bool),
})

_PLAYER_RECONSTRUCTION_SCHEMA = StrictConfigSchema(name="tennis_scene.player_reconstruction", fields={
    "enabled": ConfigField.of(bool), "reprojection_px": ConfigField.of(float, int), "joint_confidence": ConfigField.of(float, int),
    "placement": ConfigField.mapping(PLACEMENT_SCHEMA),
})

_BALL_RECONSTRUCTION_SCHEMA = StrictConfigSchema(name="tennis_scene.ball_reconstruction", fields={
    "enabled": ConfigField.of(bool), "reprojection_px": ConfigField.of(float, int), "min_frames": ConfigField.of(int),
})

_EVENT_DETECTION_SCHEMA = StrictConfigSchema(name="tennis_scene.event_detection", fields={
    "method": ConfigField.of(str, type(None)),
    "annotation_directory": ConfigField.of(str, type(None), required=False),
    "annotation_benchmark_manifest": ConfigField.of(str, type(None), required=False),
    "checkpoint": ConfigField.of(str, type(None), required=False),
    "checkpoint_sha256": ConfigField.of(str, type(None), required=False),
    "fps_tolerance": ConfigField.of(float, int, type(None), required=False),
})

_CACHE_SCHEMA = StrictConfigSchema(name="tennis_scene.cache", fields={"directory": ConfigField.of(str), "source": ConfigField.of(str), "overwrite": ConfigField.of(bool)})

_EXECUTION_SCHEMA = StrictConfigSchema(name="tennis_scene.execution", fields={
    **{name: ConfigField.of(str, required=name != EVENT_DETECTION) for name in STANDARD_COMPONENTS},
    FASTHMR_RECIPE: ConfigField.of(str, required=False),
    ECPOSE_RECIPE: ConfigField.of(str, required=False),
})

_FASTHMR_SCHEMA = StrictConfigSchema(name="tennis_scene.fasthmr", fields={
    "repository": ConfigField.of(str), "assets": ConfigField.of(str), "backend": ConfigField.of(str),
    "feature_batch_size": ConfigField.of(int), "seed": ConfigField.of(int),
})

_ECPOSE_SCHEMA = StrictConfigSchema(name="tennis_scene.ecpose", fields={
    "repository": ConfigField.of(str), "checkpoint": ConfigField.of(str),
    "model": ConfigField.of(str), "backend": ConfigField.of(str),
    "engine": ConfigField.of(str, type(None), required=False),
    "batch_size": ConfigField.of(int), "confidence": ConfigField.of(float, int),
    "box_margin": ConfigField.of(float, int),
})

_DIRECT_ANNOTATION_SCHEMA = StrictConfigSchema(name="tennis_scene.direct_annotation", fields={
    "request": ConfigField.of(str, type(None)), "request_sha256": ConfigField.of(str, type(None)),
    "bundle": ConfigField.of(str, type(None)), "bundle_sha256": ConfigField.of(str, type(None)),
    "court_detection": ConfigField.of(str), "publish_dataset": ConfigField.of(bool), "resume": ConfigField.of(str),
})

_PIPELINE_SCHEMA = StrictConfigSchema(name="tennis_scene.pipeline", fields={
    "recipe": ConfigField.of(str, required=False),
    "fasthmr": ConfigField.mapping(_FASTHMR_SCHEMA, required=False),
    "ecpose": ConfigField.mapping(_ECPOSE_SCHEMA, required=False),
    "person_tracking": ConfigField.mapping(StrictConfigSchema(name='tennis_scene.person_tracking', fields={
        'method': ConfigField.of(str), 'encoder': ConfigField.of(str), 'aflink_checkpoint': ConfigField.of(str),
    })),
    "execution": ConfigField.mapping(_EXECUTION_SCHEMA),
    "paths": ConfigField.mapping(PATHS_SCHEMA), "video_paths": ConfigField.sequence(ConfigField.of(str)),
    "camera_ids": ConfigField.sequence(ConfigField.of(str)), "output_name": ConfigField.of(str),
    "clip_id": ConfigField.of(str, type(None)),
    "direct_annotation": ConfigField.mapping(_DIRECT_ANNOTATION_SCHEMA),
    "output_directory": ConfigField.of(str), "device": ConfigField.of(str), "max_frames": ConfigField.of(int, type(None)),
    "court_kp": ConfigField.mapping(_COURT_SCHEMA), "people_models": ConfigField.mapping(_PEOPLE_MODELS_SCHEMA),
    "person_observations": ConfigField.mapping(_PERSON_OBSERVATION_SCHEMA), "ball_detection": ConfigField.mapping(_BALL_SCHEMA),
    "ball_points": ConfigField.mapping(_BALL_POINTS_SCHEMA),
    "ball_smoothing": ConfigField.mapping(_BALL_SMOOTHING_SCHEMA),
    "frame_sampling": ConfigField.mapping(_FRAME_SAMPLING_SCHEMA), "camera_geometry": ConfigField.mapping(_GEOMETRY_SCHEMA),
    "court_side": ConfigField.mapping(_COURT_SIDE_SCHEMA), "player_association": ConfigField.mapping(_PLAYER_ASSOCIATION_SCHEMA),
    "player_identity_linking": ConfigField.mapping(LINKING_SCHEMA, required=False),
    "player_reconstruction": ConfigField.mapping(_PLAYER_RECONSTRUCTION_SCHEMA), "ball_reconstruction": ConfigField.mapping(_BALL_RECONSTRUCTION_SCHEMA),
    "event_detection": ConfigField.mapping(_EVENT_DETECTION_SCHEMA, required=False),
    "gvhmr": ConfigField.mapping(_FLAG_SCHEMA), "cache": ConfigField.mapping(_CACHE_SCHEMA),
})


def pipeline_asset_configuration(
    cfg: DictConfig, *, bind_event_detection: bool = True,
) -> tuple[Mapping[str, object], RuntimePathRoots, PathResolver]:
    """Validate structure and root authorities without resolving asset children.

    Installation diagnostics must be able to reject each child independently.
    This does not construct an executable runtime configuration.
    """
    if not bind_event_detection:
        cfg = OmegaConf.masked_copy(cfg, [key for key in cfg if key != EVENT_DETECTION])
    value = _PIPELINE_SCHEMA.validate(_plain(cfg))
    if bind_event_detection and EVENT_DETECTION not in value:
        raise MissingConfigurationKeyError("Missing event_detection.method for scene reconstruction")
    roots, resolver = _roots(value["paths"])
    return value, roots, resolver


def _court_side_acquisition(
    side: Mapping[str, object], court: VideoArtifactConfig | None, resolver: PathResolver, cache_source: str,
) -> tuple[VideoArtifactConfig | None, str]:
    if "mode" not in side:
        # The schema has recognized the saved clip format containing only the six thresholds.
        return None, "warn"
    options = _mapping(side["video_shared"], name="court_side.video_shared")
    policy = validate_unobservable_policy(cast(str, options["unobservable_policy"]))
    if side["mode"] == "clip":
        if any(options[key] is not None for key in _ACQUISITION_FIELDS) or options["rebuild"] or policy != "warn":
            raise SemanticConfigurationError("Shared side options require court_side.mode=video_shared")
        return None, policy
    if side["mode"] != "video_shared":
        raise SemanticConfigurationError("court_side.mode must be clip or video_shared")
    if court is None:
        raise SemanticConfigurationError("court_side.mode=video_shared requires court_kp.mode=video_shared")
    config = VideoArtifactConfig.from_mapping({**options, "dataset_id": court.dataset_id, "video_id": court.video_id}, resolver)
    if cache_source == "load" and config.action != "load":
        raise SemanticConfigurationError("Load-only execution requires court_side.video_shared.action=load")
    return config, policy


def _court_side_thresholds(side: Mapping[str, object]) -> SideConfig:
    evidence = side.get("evidence", "ball")
    if evidence == "player":
        if "player" not in side:
            raise MissingConfigurationKeyError("Missing court_side.player for court_side.evidence=player")
        player = _mapping(side["player"], name="court_side.player")
        return PlayerCourtSideConfig(**cast(dict[str, Any], dict(player)))
    if evidence != "ball":
        raise SemanticConfigurationError("court_side.evidence must be ball or player")
    return CourtSideConfig(reprojection_px=float(cast(float, side["reprojection_px"])),
        min_motion_px=float(cast(float, side["min_motion_px"])), min_frames=cast(int, side["min_frames"]),
        max_cost=float(cast(float, side["max_cost"])), min_support=float(cast(float, side["min_support"])),
        min_margin=float(cast(float, side["min_margin"])))


@dataclass(frozen=True, slots=True)
class PipelineRuntimeConfig:
    """Automatic stage configuration; dataset callers can leave run inputs unbound."""

    roots: RuntimePathRoots
    resolver: PathResolver
    video_paths: tuple[Path, ...]
    camera_ids: tuple[str, ...]
    output_path: Path
    device: str
    max_frames: int | None
    court_kp: CourtKPConfig
    people: PeopleModelConfig
    ball_detection: BallDetectionConfig | None
    sampling_max_frames: int
    camera_geometry: CameraGeometryConfig
    court_side: SideConfig
    player_association: AssociationConfig
    reuse_clip_embeddings: bool
    association_encoder_weights: Path | None  # None: the association config scores no appearance
    human_vis_threshold: float
    person_roi_margins: tuple[float, float]
    max_tracks_per_camera: int
    player_reprojection_px: float
    joint_confidence: float
    player_placement: TemporalPlacementConfig
    ball_reprojection_px: float
    ball_min_frames: int
    cache_directory: Path
    cache_source: str
    cache_overwrite: bool
    enabled: Mapping[str, bool]
    processing_settings: Mapping[str, object]
    component_sources: Mapping[str, str]
    tracking: TrackingConfig
    tracking_encoder_weights: Path
    aflink_checkpoint: Path
    merge_duplicate_person_boxes: bool
    ball_smoothing: TemporalSmoothingConfig
    ball_points: BallPointsConfig
    ball_method: str
    direct_annotation: DirectAnnotationConfig | None
    clip_id: str | None
    video_court: VideoArtifactConfig | None
    video_court_drift: DriftReference | None
    video_court_unobservable_policy: str
    video_court_side: VideoArtifactConfig | None
    court_side_unobservable_policy: str
    recipe: RecipeName
    fasthmr: FastHMRConfig | None
    ecpose: ECPoseConfig | None
    event_detection: EventDetectionConfig | None
    player_identity_linking: PlayerIdentityLinkingConfig | None

    def __post_init__(self) -> None:
        parse_recipe(self.recipe)
        if self.people.uses_alternative_models and self.recipe in {ECPOSE_RECIPE, FASTHMR_RECIPE}:
            raise SemanticConfigurationError("RF-DETR-L and RTMPose-X require a standard people recipe")
        if (self.recipe == FASTHMR_RECIPE) != (self.fasthmr is not None):
            raise SemanticConfigurationError("FastHMR options require recipe=fasthmr, and vice versa")
        if (self.recipe == ECPOSE_RECIPE) != (self.ecpose is not None):
            raise SemanticConfigurationError("ECPose options require recipe=ecpose, and vice versa")
        if self.ecpose is not None:
            if not self.enabled["person_observations"]:
                raise SemanticConfigurationError("recipe=ecpose requires person_observations.enabled=true")
            if self.merge_duplicate_person_boxes:
                raise SemanticConfigurationError("recipe=ecpose requires merge_duplicate_person_boxes=false")
            if self.direct_annotation is not None:
                raise SemanticConfigurationError("recipe=ecpose is unavailable for direct_annotation")
        if self.recipe == FASTHMR_RECIPE:
            if not self.enabled["gvhmr"]:
                raise SemanticConfigurationError("recipe=fasthmr requires body recovery enabled (gvhmr.enabled=true)")
            if self.direct_annotation is not None:
                raise SemanticConfigurationError("recipe=fasthmr is unavailable for direct_annotation")
        if self.omit_ball_components:
            requested = [f"execution.{stage}=load" for stage in ("ball_detection", "ball_points", "ball_triangulation")
                         if self.component_sources.get(stage) == "load"]
            if requested:
                raise SemanticConfigurationError(f"Player-only reconstruction omits the requested ball stages ({', '.join(requested)})")

    @property
    def court_side_evidence(self) -> EvidenceKind:
        return evidence_kind(self.court_side)

    @property
    def omit_ball_components(self) -> bool:
        return self.court_side_evidence == "player" and not self.enabled["ball_detection"]

    def require_event_detection(self) -> EventDetectionConfig:
        if self.event_detection is None:
            raise SemanticConfigurationError("Scene reconstruction requires a bound event_detection.method")
        return self.event_detection

    @classmethod
    def from_config(
        cls, cfg: DictConfig, *, bind_inputs: bool = True, bind_event_detection: bool = True,
    ) -> PipelineRuntimeConfig:
        """Bind reconstruction settings, or explicitly omit events for stage-only use."""
        value, roots, resolver = pipeline_asset_configuration(cfg, bind_event_detection=bind_event_detection)
        recipe = parse_recipe(value.get("recipe", STANDARD_RECIPE))
        raw_videos = _sequence(value["video_paths"], name="video_paths") if bind_inputs else ()
        raw_cameras = _sequence(value["camera_ids"], name="camera_ids") if bind_inputs else ()
        if bind_inputs and (not 3 <= len(raw_videos) <= 5 or len(raw_videos) != len(raw_cameras)):
            raise SemanticConfigurationError("Automatic reconstruction requires 3..5 synchronized video paths and camera IDs")
        camera_ids = tuple(cast(str, x) for x in raw_cameras)
        if len(set(camera_ids)) != len(camera_ids) or any(not x.strip() for x in camera_ids):
            raise SemanticConfigurationError("Camera IDs must be nonempty and unique")
        video_paths = tuple(resolver.resolve(PathRole.DATA, cast(str, x)) for x in raw_videos)
        output_name = _single_component(cast(str, value["output_name"]), name="output_name")
        output_directory = resolver.resolve(PathRole.OUTPUT, cast(str, value["output_directory"]))
        device = cast(str, value["device"])
        if not device.strip():
            raise SemanticConfigurationError("Pipeline device must be explicit")
        max_frames = cast(int | None, value["max_frames"])
        if max_frames is not None:
            _positive(max_frames, name="max_frames")
        cache = _mapping(value["cache"], name="cache")
        cache_source = cast(str, cache["source"])
        if cache_source not in ("execute", "load") or (cache_source == "load" and cache["overwrite"]):
            raise SemanticConfigurationError("Cache source must be execute/load; load forbids overwrite")
        cache_directory = resolver.resolve(PathRole.ARTIFACT, cast(str, cache["directory"]))
        court = _mapping(value["court_kp"], name="court_kp")
        if court['mode'] not in {'clip', 'video_shared'}:
            raise SemanticConfigurationError('court_kp.mode must be clip or video_shared')
        shared_values = _mapping(court['video_shared'], name='court_kp.video_shared')
        unobservable_policy = validate_unobservable_policy(cast(str, shared_values['unobservable_policy']))
        video_court = VideoArtifactConfig.from_mapping(shared_values, resolver) if court['mode'] == 'video_shared' else None
        drift_directory, drift_digest = shared_values['drift_directory'], shared_values['drift_digest']
        if (drift_directory is None) != (drift_digest is None):
            raise SemanticConfigurationError('Drift evidence requires both directory and content digest')
        video_court_drift = None if drift_directory is None else DriftReference(
            resolver.resolve(PathRole.ARTIFACT, cast(str, drift_directory)), cast(str, drift_digest))
        if video_court_drift is not None and (video_court is None or video_court.action != 'load'):
            raise SemanticConfigurationError('Separate drift evidence requires an immutable shared-court load')
        if video_court is not None:
            direct_values = _mapping(value['direct_annotation'], name='direct_annotation')
            if (_mapping(value['ball_detection'], name='ball_detection')['method'] == 'gpt_annotation'
                    or any(direct_values[key] is not None for key in ('request', 'bundle'))):
                raise SemanticConfigurationError('video_shared does not support direct_annotation/fixed geometry import')
        if video_court is None and (any(shared_values[key] is not None for key in shared_values if key not in {'rebuild', 'unobservable_policy'})
                                    or shared_values['rebuild'] or unobservable_policy != 'warn'):
            raise SemanticConfigurationError('Shared court options require court_kp.mode=video_shared')
        if video_court is not None and (max_frames is not None or (cache_source == 'load' and video_court.action != 'load')):
            raise SemanticConfigurationError('Shared court requires complete clips and explicit load for load-only execution')
        from src.tasks.court_detection.geometry.paint_observations import PaintConfig

        region_config = dict(_mapping(court["region_search"], name="court.region_search"))
        region_config["paint"] = PaintConfig(**cast(dict[str, Any], region_config["paint"]))
        court_config = CourtKPConfig(
            checkpoint=resolver.resolve(PathRole.CHECKPOINT, cast(str, court["checkpoint"])), device=device,
            subpixel_refine=cast(bool, court["subpixel_refine"]),
            postprocess=HybridHomographyConfig(**cast(dict[str, Any], dict(_mapping(court["postprocess"], name="court.postprocess")))),
            region_search=CourtRegionSearchConfig(**cast(dict[str, Any], region_config)),
            resolver=resolver,
        )
        models = _mapping(value["people_models"], name="people_models")
        detector, pose = people_model_names(models)
        output_path = resolver.validate(
            PathRole.OUTPUT, recipe_directory(output_directory, recipe, people_models=(detector, pose)) / f"{output_name}.npz",
        )
        runtime = SubmoduleRuntimeConfig.from_mapping(
            _mapping(models["runtime"], name="people_models.runtime"), resolver=resolver)
        if runtime.device != device:
            raise SemanticConfigurationError("People model device must equal pipeline device")
        people = PeopleModelConfig(
            dino_checkpoint=resolver.resolve(PathRole.CHECKPOINT, cast(str, models["dino_checkpoint"])),
            dino_repository=resolver.resolve(PathRole.EXTERNAL_ASSET, cast(str, models["dino_repository"])),
            vitpose_checkpoint=resolver.resolve(PathRole.CHECKPOINT, cast(str, models["vitpose_checkpoint"])),
            hmr2_checkpoint=resolver.resolve(PathRole.CHECKPOINT, cast(str, models["hmr2_checkpoint"])),
            gvhmr_checkpoint=resolver.resolve(PathRole.CHECKPOINT, cast(str, models["gvhmr_checkpoint"])),
            body_models_dir=resolver.resolve(PathRole.CHECKPOINT, cast(str, models["body_models_dir"])),
            smpl_assets=SmplAssetPaths.from_mapping(_mapping(models["smpl_assets"], name="smpl_assets"), resolver=resolver), runtime=runtime,
            detector=detector,
            pose=pose,
            rfdetr_checkpoint=(resolver.resolve(PathRole.CHECKPOINT, cast(str, models["rfdetr_checkpoint"]))
                               if "rfdetr_checkpoint" in models else None),
            rtmpose_checkpoint=(resolver.resolve(PathRole.CHECKPOINT, cast(str, models["rtmpose_checkpoint"]))
                                if "rtmpose_checkpoint" in models else None),
        )
        tracking_section = _mapping(value['person_tracking'], name='person_tracking')
        tracking = TrackingConfig(method=cast(str, tracking_section['method']), encoder=cast(str, tracking_section['encoder']),
                                  features=FeatureConfig(bbox_enlarge=runtime.tracking.bbox_enlarge,
                                                         appearance_batch_size=runtime.clip_reid.batch_size))
        tracking_weights = encoder_weights(tracking.encoder, checkpoint_root=roots.checkpoint_root,
                                           external_root=roots.external_asset_root)
        aflink_checkpoint = resolver.resolve(PathRole.CHECKPOINT, cast(str, tracking_section['aflink_checkpoint']))
        side = _mapping(value["court_side"], name="court_side")
        court_side = _court_side_thresholds(side)
        video_court_side, side_policy = _court_side_acquisition(side, video_court, resolver, cache_source)
        ball_section = _mapping(value["ball_detection"], name="ball_detection")
        ball_method = cast(str, ball_section["method"])
        if ball_method not in {"model", "gpt_annotation"}:
            raise SemanticConfigurationError("ball_detection.method must be model/gpt_annotation")
        direct = _mapping(value["direct_annotation"], name="direct_annotation")
        direct_config = None
        if ball_method == "gpt_annotation":
            import re
            if evidence_kind(court_side) == "player":
                raise SemanticConfigurationError("GPT annotation imports a fixed court side and cannot use court_side.evidence=player")
            if any(direct[k] is None for k in ("request", "request_sha256", "bundle", "bundle_sha256")):
                raise SemanticConfigurationError("GPT annotation requires a pinned request and fixed geometry bundle")
            if any(re.fullmatch(r"[0-9a-f]{64}", str(direct[k])) is None for k in ("request_sha256", "bundle_sha256")):
                raise SemanticConfigurationError("Annotation request/bundle digests must be SHA256")
            if direct["court_detection"] not in {"stored_artifact", "verified_calibration_frame0"} or direct["resume"] not in {"workflow", "publication"}:
                raise SemanticConfigurationError("Unknown direct annotation court storage or resume mode")
            direct_config = DirectAnnotationConfig(
                request=resolver.resolve(PathRole.ARTIFACT, cast(str, direct["request"])),
                request_sha256=cast(str, direct["request_sha256"]),
                bundle=resolver.resolve(PathRole.ARTIFACT, cast(str, direct["bundle"])),
                bundle_sha256=cast(str, direct["bundle_sha256"]),
                court_detection=cast(Any, direct["court_detection"]),
                publish_dataset=cast(bool, direct["publish_dataset"]), resume=cast(Any, direct["resume"]),
            )
            if not ball_section["enabled"]:
                raise SemanticConfigurationError("GPT annotation requires ball_detection.enabled")
            ball_config = None
        else:
            if any(direct[k] is not None for k in ("request", "request_sha256", "bundle", "bundle_sha256")) or direct["publish_dataset"] or direct["resume"] != "workflow":
                raise SemanticConfigurationError("Direct annotation options require ball_detection.method=gpt_annotation")
            if evidence_kind(court_side) == "player" and not ball_section["enabled"]:
                ball_config = None
            else:
                if ball_section["checkpoint"] is None:
                    raise SemanticConfigurationError("Model ball detection requires a checkpoint")
                ball_config = build_ball_detection_config(ball_section, resolver, device=device)
        points = _mapping(value["ball_points"], name="ball_points")
        ball_points = BallPointsConfig(
            cast(BallPointsMethod, points["method"]), cast(int, points["max_candidates"]),
            WasbConfig(**cast(dict[str, Any], points["wasb"])),
            TrackletDPConfig(**cast(dict[str, Any], points["tracklet_dp"])),
        )
        if ball_points.method != "current" and (ball_config is None or not ball_section["enabled"]):
            raise SemanticConfigurationError("Evidence-based ball points require ball_detection.method=model and enabled=true")
        if ball_config is not None and ball_points.max_candidates > ball_config.candidates.max_candidates:
            raise SemanticConfigurationError("ball_points.max_candidates exceeds ball_detection.candidates.max_candidates")
        ball_smoothing = TemporalSmoothingConfig(**cast(dict[str, Any], dict(_mapping(value["ball_smoothing"], name="ball_smoothing"))))
        sampling_max_frames = cast(int, _mapping(value["frame_sampling"], name="frame_sampling")["max_frames"])
        _positive(sampling_max_frames, name="frame_sampling.max_frames")
        geometry = CameraGeometryConfig(**cast(dict[str, Any], dict(_mapping(value["camera_geometry"], name="camera_geometry"))))
        if bind_inputs and geometry.reference_camera is not None and geometry.reference_camera not in camera_ids:
            raise SemanticConfigurationError("Reference camera must be in the source camera IDs")
        association_section = _mapping(value["player_association"], name="player_association")
        reuse_clip_embeddings = cast(bool, association_section["reuse_clip_embeddings"])
        association = load_association_config(resolver.resolve(PathRole.PROJECT, DEFAULT_ASSOCIATION_CONFIG.relative_to(PROJECT_ROOT)),
                                              players_per_side=cast(int, association_section["players_per_side"]))
        association_weights = None if association.appearance is None else encoder_weights(
            association.appearance.encoder, checkpoint_root=roots.checkpoint_root, external_root=roots.external_asset_root)
        person = _mapping(value["person_observations"], name="person_observations")
        player = _mapping(value["player_reconstruction"], name="player_reconstruction")
        ball = _mapping(value["ball_reconstruction"], name="ball_reconstruction")
        visibility = float(cast(float, person["visibility_threshold"]))
        _unit_interval(visibility, name="person visibility")
        margins = (float(cast(float, person["sideline_margin_m"])), float(cast(float, person["baseline_margin_m"])))
        for margin in margins:
            if not math.isfinite(margin) or margin < 0:
                raise SemanticConfigurationError("Court ROI margins must be finite and nonnegative")
        max_tracks = cast(int, person["max_tracks_per_camera"])
        _positive(max_tracks, name="person_observations.max_tracks_per_camera")
        player_error, ball_error = float(cast(float, player["reprojection_px"])), float(cast(float, ball["reprojection_px"]))
        for error in (player_error, ball_error):
            if not math.isfinite(error) or error <= 0:
                raise SemanticConfigurationError("Reprojection thresholds must be finite and positive")
        joint_confidence = float(cast(float, player["joint_confidence"]))
        placement_values = dict(_mapping(player["placement"], name="player_reconstruction.placement"))
        placement = TemporalPlacementConfig(**cast(dict[str, Any], placement_values))
        gvhmr_fields = placement_values.keys() & GVHMR_PLACEMENT_FIELDS.keys()
        if recipe == FASTHMR_RECIPE and gvhmr_fields:
            fields = ", ".join(sorted(gvhmr_fields))
            raise SemanticConfigurationError(
                f"recipe=fasthmr does not support GVHMR placement settings {fields}"
            )
        _unit_interval(joint_confidence, name="joint_confidence")
        _positive(cast(int, ball["min_frames"]), name="ball_min_frames")
        enabled = {key: cast(bool, _mapping(value[key], name=key)["enabled"]) for key in OPTIONAL_FEATURES}
        validate_requested_features(enabled)
        component_sources = {name: str(mode) for name, mode in _mapping(value["execution"], name="execution").items()}
        if bind_event_detection and EVENT_DETECTION not in component_sources:
            raise MissingConfigurationKeyError("Missing execution.event_detection for scene reconstruction")
        if not bind_event_detection:
            component_sources.pop(EVENT_DETECTION, None)
        if any(mode not in {"execute", "load"} for mode in component_sources.values()):
            raise SemanticConfigurationError("Component execution modes must be execute/load")
        fasthmr = None
        if recipe == FASTHMR_RECIPE:
            if "fasthmr" not in value:
                raise MissingConfigurationKeyError("recipe=fasthmr requires fasthmr configuration")
            fast_options = _mapping(value["fasthmr"], name="fasthmr")
            backend = fast_options["backend"]
            if backend not in ("pt32", "pt16"):
                raise SemanticConfigurationError("FastHMR supports pt32 and pt16; a TRT16 engine has not been validated")
            batch_size = cast(int, fast_options["feature_batch_size"])
            _positive(batch_size, name="fasthmr.feature_batch_size")
            seed = cast(int, fast_options["seed"])
            if not 0 <= seed < 2**63:
                raise SemanticConfigurationError("fasthmr.seed must be a nonnegative signed 64-bit integer")
            fasthmr = FastHMRConfig(
                resolver.resolve(PathRole.EXTERNAL_ASSET, cast(str, fast_options["repository"])),
                resolver.resolve(PathRole.CHECKPOINT, cast(str, fast_options["assets"])),
                people.smpl_assets.smpl_coco17_regressor, device, backend, batch_size, seed,
            )
            for name in ("hmr2_features", "gvhmr"):
                if component_sources.pop(name) == "load":
                    raise SemanticConfigurationError(f"recipe=fasthmr has no execution.{name} stage")
            component_sources.setdefault(FASTHMR_RECIPE, "execute")
        elif "fasthmr" in value or FASTHMR_RECIPE in component_sources:
            raise SemanticConfigurationError("FastHMR options and execution.fasthmr require recipe=fasthmr")
        ecpose = None
        if recipe == ECPOSE_RECIPE:
            if "ecpose" not in value:
                raise MissingConfigurationKeyError("recipe=ecpose requires ecpose configuration")
            options = _mapping(value["ecpose"], name="ecpose")
            engine = options.get("engine")
            ecpose = ECPoseConfig(
                repository=resolver.resolve(PathRole.EXTERNAL_ASSET, cast(str, options["repository"])),
                checkpoint=resolver.resolve(PathRole.CHECKPOINT, cast(str, options["checkpoint"])),
                model_id=cast(str, options["model"]), backend=cast(str, options["backend"]),
                device=device, batch_size=cast(int, options["batch_size"]),
                confidence=float(cast(float, options["confidence"])),
                box_margin=float(cast(float, options["box_margin"])),
                engine=None if engine is None else resolver.resolve(PathRole.CHECKPOINT, cast(str, engine)),
            )
            component_sources.setdefault(ECPOSE_RECIPE, "execute")
        elif "ecpose" in value or ECPOSE_RECIPE in component_sources:
            raise SemanticConfigurationError("ECPose options and execution.ecpose require recipe=ecpose")
        if ball_method == "gpt_annotation":
            if not enabled["ball_reconstruction"]:
                raise SemanticConfigurationError("GPT scene annotation requires ball reconstruction")
            component_sources.update(dict.fromkeys(("court_detection", "court_calibration", "court_side", "camera_alignment", "ball_detection"), "load"))
            if cache_source == "load" and direct_config is not None and direct_config.resume != "publication":
                raise SemanticConfigurationError("Use direct_annotation.resume=publication for publication-only recovery")
        settings = {key: item for key, item in value.items() if key not in {"paths", "video_paths", "camera_ids",
            "output_name", "output_directory", "cache", "max_frames", "recipe", "player_identity_linking"}}
        linking = (PlayerIdentityLinkingConfig.from_mapping(_mapping(value["player_identity_linking"], name="player_identity_linking"), resolver)
                   if "player_identity_linking" in value else None)
        if isinstance(court_side, PlayerCourtSideConfig):
            settings["court_side"] = {"evidence": "player", "player": side["player"]}
        else:
            settings["court_side"] = {k: v for k, v in side.items() if k not in {"mode", "video_shared", "evidence", "player"}}
        if video_court_side is not None:
            settings["court_side"] = {**cast(dict[str, Any], settings["court_side"]), "mode": "video_shared", "unobservable_policy": side_policy}
        if video_court is not None:
            if direct_config is not None or ball_method == 'gpt_annotation':
                raise SemanticConfigurationError('video_shared does not support direct_annotation/fixed geometry import')
            settings['court_kp'] = {'mode': 'video_shared', 'unobservable_policy': unobservable_policy}
        event_detection = None
        if bind_event_detection:
            event = _mapping(value[EVENT_DETECTION], name=EVENT_DETECTION)
            annotation_directory = cast(str | None, event.get("annotation_directory"))
            benchmark_manifest = cast(str | None, event.get("annotation_benchmark_manifest"))
            event_checkpoint = cast(str | None, event.get("checkpoint"))
            tolerance = cast(float | int | None, event.get("fps_tolerance"))
            event_detection = EventDetectionConfig(
                cast(EventSource, event["method"]),
                annotation_directory=None if annotation_directory is None else resolver.resolve(PathRole.DATA, annotation_directory),
                annotation_benchmark_manifest=None if benchmark_manifest is None else resolver.resolve(PathRole.DATA, benchmark_manifest),
                checkpoint=None if event_checkpoint is None else resolver.resolve(PathRole.CHECKPOINT, event_checkpoint),
                checkpoint_sha256=cast(str | None, event.get("checkpoint_sha256")),
                fps_tolerance=None if tolerance is None else float(tolerance),
                device=device,
            )
        return cls(roots, resolver, video_paths, camera_ids, output_path, device, max_frames, court_config, people, ball_config,
            sampling_max_frames, geometry, court_side, association, reuse_clip_embeddings, association_weights, visibility, margins, max_tracks, player_error, joint_confidence, placement, ball_error, cast(int, ball["min_frames"]),
            cache_directory, cache_source, cast(bool, cache["overwrite"]), enabled, settings, component_sources,
            tracking, tracking_weights, aflink_checkpoint, cast(bool, models['merge_duplicate_person_boxes']), ball_smoothing,
            ball_points, ball_method, direct_config, cast(str | None, value["clip_id"]), video_court, video_court_drift, unobservable_policy,
            video_court_side, side_policy, recipe, fasthmr, ecpose, event_detection, linking)


_VIDEO_BATCH_SCHEMA = StrictConfigSchema(
    name="tennis_scene.run_video_batch",
    fields={**_GENERATE_SCHEMA.fields, "video_id": ConfigField.of(str),
            "pipeline_config": ConfigField.of(str), "progress_directory": ConfigField.of(str),
            "batching": ConfigField.of(dict), "record_cuda": ConfigField.of(bool),
            "record_cuda_synchronize": ConfigField.of(bool), "record_sample_interval": ConfigField.of(float, int)},
)


@dataclass(frozen=True, slots=True)
class VideoBatchRuntimeConfig:
    generation: GenerateDatasetRuntimeConfig
    video_id: str
    pipeline_config: str
    progress_directory: Path
    batching: BatchConfig
    record_cuda: bool
    record_cuda_synchronize: bool
    record_sample_interval: float


def parse_video_batch_config(cfg: DictConfig) -> VideoBatchRuntimeConfig:
    from src.tennis_scene.generate_dataset.manifest import validate_id_component

    value = _VIDEO_BATCH_SCHEMA.validate(_plain(cfg))
    generation = _generate_dataset_runtime(value)
    video_id = validate_id_component(cast(str, value["video_id"]), field_name="video_id")
    pipeline_config = cast(str, value["pipeline_config"])
    if pipeline_config not in {"pipeline", "pipeline_x3d_dpt"}:
        raise SemanticConfigurationError("pipeline_config must select pipeline or pipeline_x3d_dpt")
    batch_value = dict(cast(dict[str, Any], value["batching"]))
    try:
        batching = BatchConfig(sizes=BatchSizes(**batch_value.pop("sizes")), **batch_value)
    except (TypeError, ValueError, KeyError) as error:
        raise SemanticConfigurationError(f"Invalid batching configuration: {error}") from error
    sample_interval = float(cast(float, value["record_sample_interval"]))
    if not math.isfinite(sample_interval) or sample_interval <= 0:
        raise SemanticConfigurationError("record_sample_interval must be finite and positive")
    return VideoBatchRuntimeConfig(generation, video_id, pipeline_config,
        PathResolver(generation.roots).resolve(PathRole.OUTPUT, cast(str, value["progress_directory"])), batching,
        cast(bool, value["record_cuda"]), cast(bool, value["record_cuda_synchronize"]), sample_interval)


def validate_video_batch_boundary(cfg: DictConfig) -> None:
    parse_video_batch_config(cfg)


def build_ball_detection_config(
    settings: Mapping[str, object], resolver: PathResolver, *, device: str
) -> BallDetectionConfig:
    """Compose the shared, strictly validated scene ball detector contract."""
    ball = _BALL_SCHEMA.validate(settings)
    gate = _mapping(ball["trajectory_gate"], name="ball_detection.trajectory_gate")
    candidates = _mapping(ball["candidates"], name="ball_detection.candidates")
    image_size = parse_hw(ball["image_size"], name="ball_detection.image_size")
    batch_size = cast(int, ball["batch_size"])
    _positive(batch_size, name="ball_detection.batch_size")
    prefetch_batches = cast(int, ball["prefetch_batches"])
    if prefetch_batches < 0:
        raise SemanticConfigurationError(
            "ball_detection.prefetch_batches must be >= 0."
        )
    score_threshold = cast(float, ball["score_threshold"])
    _unit_interval(score_threshold, name="ball_detection.score_threshold")
    window_stride = cast(int | None, ball["window_stride"])
    if window_stride is not None:
        _positive(window_stride, name="ball_detection.window_stride")
    tail_policy = cast(str, ball["tail_policy"])
    if tail_policy not in {"drop", "backfill"}:
        raise SemanticConfigurationError(
            "ball_detection.tail_policy must be 'drop' or 'backfill'."
        )
    overlap_aggregation = cast(str, ball["overlap_aggregation"])
    if overlap_aggregation not in {"last_window_wins", "max_score", "nearest_window_centre_then_earlier_start"}:
        raise SemanticConfigurationError(
            "ball_detection.overlap_aggregation must be 'last_window_wins' "
            ", 'max_score' or 'nearest_window_centre_then_earlier_start'."
        )
    if overlap_aggregation == "nearest_window_centre_then_earlier_start" and tail_policy != "backfill":
        raise SemanticConfigurationError("Centre selection requires tail_policy=backfill.")
    gate_residual = float(cast(float | int, gate["max_residual_px"]))
    gate_support = cast(int, gate["k_support"])
    gate_gap = cast(int, gate["max_support_gap"])
    gate_passes = cast(int, gate["max_passes"])
    _positive(gate_residual, name="ball_detection.trajectory_gate.max_residual_px")
    _positive(gate_support, name="ball_detection.trajectory_gate.k_support")
    if gate_gap < 0:
        raise SemanticConfigurationError(
            "ball_detection.trajectory_gate.max_support_gap must be >= 0."
        )
    _positive(gate_passes, name="ball_detection.trajectory_gate.max_passes")
    return BallDetectionConfig(
        model_type=cast(str, ball["model_type"]),
        input_channels=cast(int, ball["input_channels"]),
        num_frames=cast(int, ball["num_frames"]),
        precision=cast(str, ball["precision"]),
        compile_mode=cast(str, ball["compile_mode"]),
        checkpoint=resolver.resolve(
            PathRole.CHECKPOINT, cast(str, ball["checkpoint"])
        ),
        batch_size=batch_size,
        device=device,
        image_size=image_size,
        normalize_imagenet=cast(bool, ball["normalize_imagenet"]),
        score_threshold=score_threshold,
        subpixel_refine=cast(bool, ball["subpixel_refine"]),
        checkpoint_strict=cast(bool, ball["checkpoint_strict"]),
        checkpoint_weights_only=cast(bool, ball["checkpoint_weights_only"]),
        prefetch_batches=prefetch_batches,
        window_stride=window_stride,
        tail_policy=tail_policy,
        overlap_aggregation=overlap_aggregation,
        pin_memory=cast(bool, ball["pin_memory"]),
        trajectory_gate=TrajectoryGateConfig(
            enabled=cast(bool, gate["enabled"]),
            max_residual_px=gate_residual,
            k_support=gate_support,
            max_support_gap=gate_gap,
            max_passes=gate_passes,
        ),
        candidates=BallCandidateConfig(
            max_candidates=cast(int, candidates["max_candidates"]),
            nms_kernel=cast(int, candidates["nms_kernel"]),
            patch_size=cast(int, candidates["patch_size"]),
        ),
        resolver=resolver,
    )


def validate_pipeline_boundary(cfg: DictConfig) -> None:
    """Validate the complete reconstruction pipeline boundary."""
    PipelineRuntimeConfig.from_config(cfg)
