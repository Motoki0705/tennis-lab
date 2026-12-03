"""Selected model components and their bound asset identities."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.submodules.models.ecpose.inference import require_weight
from src.submodules.models.fasthmr.assets import require_checkpoint_sha256
from src.submodules.smpl_assets import require_smpl_asset
from src.tasks.person_tracking.court_linking import LinkingConfig
from src.tasks.player_association.appearance.encoders import build_encoder
from src.tasks.player_association.appearance.sampling import CropSamplingConfig
from src.tennis_scene.pipeline.components.ball.ball_annotations import (
    ImportedBallAnnotationModule,
)
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionModule
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementModule
from src.tennis_scene.pipeline.components.body.ecpose import (
    ECPoseDetectionsModule,
    ECPoseFeaturesModule,
    ECPoseModule,
)
from src.tennis_scene.pipeline.components.body.fasthmr import FastHMRModule
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRModule
from src.tennis_scene.pipeline.components.body.hmr2_features import HMR2FeaturesModule
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPModule
from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
)
from src.tennis_scene.pipeline.components.people.identity import (
    PLAYER_ASSOCIATION,
    PlayerAssociationModule,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionModule,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesModule,
    PersonPoseFeaturesModule,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingModule,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionModule,
)
from src.tennis_scene.pipeline.components.people.pose_estimation import (
    PoseEstimationModule,
)
from src.tennis_scene.pipeline.recipes.registry import (
    ECPOSE_RECIPE,
    FASTHMR_RECIPE,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    model_identities,
)
from src.tennis_scene.pipeline.runtime.model_resources import appearance_model
from src.utils.io import json_value

if TYPE_CHECKING:
    from src.submodules.configuration import (
        DinoDetectorRuntimeConfig,
        RFDetrRuntimeConfig,
        RTMPoseRuntimeConfig,
        ViTPoseRuntimeConfig,
    )
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig


def standard_model_components(
    cfg: PipelineRuntimeConfig, ids: tuple[str, ...]
) -> dict[str, Any]:
    """One set of model constructors for node identities and publication markers.

    Construction is CPU-only. Only the selected, non-overridden node's settings
    bind required assets; no model is loaded while planning or publishing.
    """
    people, body = cfg.enabled["person_observations"], cfg.enabled["gvhmr"]
    association = cfg.player_association
    name = None if association.appearance is None else association.appearance.encoder

    def appearance(profile: str, checkpoint: Path) -> Any:
        return appearance_model(
            profile,
            checkpoint,
            cfg.device,
            partial(
                build_encoder,
                profile,
                checkpoint=checkpoint,
                checkpoint_root=cfg.roots.checkpoint_root,
                external_root=cfg.roots.external_asset_root,
                device=cfg.device,
            ),
            repository=cfg.roots.external_asset_root / "dinov3"
            if profile.startswith("dinov3_")
            else None,
            clip=cfg.people.runtime.clip_reid,
        )

    encoder = (
        None
        if not people or name is None or cfg.association_encoder_weights is None
        else appearance(name, cfg.association_encoder_weights)
    )
    tracking = (
        None
        if not people
        else appearance(cfg.tracking.encoder, cfg.tracking_encoder_weights)
    )
    if cfg.ecpose is None:
        pose = PersonPoseFeaturesModule(
            cfg.people, cfg.tracking.features, enabled=people
        )
        pose_spec, pose_preprocessing = pose.model_specs().get("pose"), None
        people_inference: dict[str, Any] = {
            "person_detection": PersonDetectionModule(
                cfg.people,
                enabled=people,
                merge_duplicates=cfg.merge_duplicate_person_boxes,
            ),
            "person_pose_features": pose,
        }
    else:
        ecpose = ECPoseModule(cfg.ecpose)
        pose_spec, pose_preprocessing = ecpose.spec, ecpose.cache_identity()
        people_inference = {
            ECPOSE_RECIPE: ecpose,
            "person_detection": ECPoseDetectionsModule(),
            "person_pose_features": ECPoseFeaturesModule(),
        }
    selection, sampling = (
        LinkingConfig(max_candidates=cfg.max_tracks_per_camera),
        CropSamplingConfig(),
    )
    body_inference = (
        {
            "hmr2_features": HMR2FeaturesModule(cfg.people, enabled=body),
            "gvhmr": GVHMRModule(cfg.people, enabled=body),
        }
        if cfg.fasthmr is None
        else {FASTHMR_RECIPE: FastHMRModule(cfg.fasthmr)}
    )
    return {
        "court_detection": CourtKPModule(cfg.court_kp),
        **(
            {
                "ball_detection": ImportedBallAnnotationModule()
                if cfg.ball_detection is None
                else BallDetectionModule(cfg.ball_detection)
            }
            if not cfg.omit_ball_components
            else {}
        ),
        **people_inference,
        "person_appearance_features": PersonAppearanceFeaturesModule(
            tracking,
            cfg.tracking.features,
            enabled=people,
            capture_frame_sha256=cfg.reuse_clip_embeddings,
        ),
        "person_tracking": PersonTrackingModule(
            cfg.tracking,
            aflink_checkpoint=cfg.aflink_checkpoint,
            enabled=people,
            expected_pose=pose_spec,
            expected_encoder=tracking,
            pose_preprocessing=pose_preprocessing,
        ),
        "player_selection": PlayerSelectionModule(
            selection,
            footpoints=association.footpoints,
            sampling=sampling,
            encoder=encoder,
            encoder_name=name if encoder is not None else None,
            device=cfg.device,
            enabled=people,
        ),
        "pose_estimation": PoseEstimationModule(
            cfg.people, require_evidence=people, enabled=people
        ),
        PLAYER_ASSOCIATION: PlayerAssociationModule(
            ids,
            association,
            sampling=sampling,
            device=cfg.device,
            enabled=people,
            encoder=encoder,
            reuse_clip_embeddings=cfg.reuse_clip_embeddings,
            feature_config=cfg.tracking.features,
        ),
        **body_inference,
        "body_placement": BodyPlacementModule(
            ids,
            cfg.people,
            cfg.player_placement,
            reprojection_px=cfg.player_reprojection_px,
            enabled=body,
            fasthmr=cfg.fasthmr,
        ),
    }


def declared_model_identities(
    cfg: PipelineRuntimeConfig, stage: str, component: Any
) -> dict[str, Any]:
    # Shared/imported Court and disabled pose consume persisted observations.
    # Standalone PoseEstimationModule keeps its optional inference API, but the
    # disabled standard recipe has no person tracks and no model demand.
    if (
        stage == "court_detection"
        and (cfg.direct_annotation is not None or cfg.video_court is not None)
        or stage == "pose_estimation"
        and not cfg.enabled["person_observations"]
        or not isinstance(component, InferenceComponent)
    ):
        return {}
    specs = component.model_specs()
    file_identity = cfg.court_kp.asset_catalog.file_identity
    if cfg.fasthmr is None or stage not in {FASTHMR_RECIPE, "body_placement"}:
        identities = dict(model_identities(specs, file_identity))
        if cfg.ecpose is not None and stage == ECPOSE_RECIPE:
            checkpoint_identity = identities[ECPOSE_RECIPE]["assets"]["checkpoint"]
            require_weight(
                cfg.ecpose.checkpoint,
                cfg.ecpose.release,
                sha256=checkpoint_identity["sha256"],
            )
        return identities
    pins = {path: name for name, path in cfg.fasthmr.pinned_weights.items()}

    def bind_pinned_asset(path: Path) -> dict[str, Any]:
        identity: dict[str, Any] = file_identity(path)
        name = pins.get(path)
        if name is not None:
            require_checkpoint_sha256(name, path, identity["sha256"])
        return identity

    return dict(model_identities(specs, bind_pinned_asset))


def publication_model_identities(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    identities = {
        stage: declared_model_identities(cfg, stage, component)
        for stage, component in standard_model_components(cfg, ()).items()
    }
    identities[EVENT_DETECTION] = model_identities(
        cfg.require_event_detection().model_specs(),
        cfg.court_kp.asset_catalog.file_identity,
    )
    return identities


def enabled_model_assets(cfg: PipelineRuntimeConfig) -> dict[str, Path]:
    """Checkpoint inputs for preflight (including non-model AFLink).

    Complete model/implementation inventories are bound by the ModelSpec-based
    ``publication_model_identities`` and ``declared_model_identities`` helpers.
    """
    people, body = cfg.enabled["person_observations"], cfg.enabled["gvhmr"]
    body_assets = (
        cfg.people.body_assets()
        if cfg.fasthmr is None
        else {
            f"fasthmr_{name}": path
            for name, path in {
                **cfg.fasthmr.inference_weights,
                **cfg.fasthmr.geometry_weights,
            }.items()
        }
    )
    person_assets = (
        {
            "detector"
            if cfg.people.detector == "dino"
            else cfg.people.detector: cfg.people.detection_assets()["checkpoint"],
            "vitpose"
            if cfg.people.pose == "vitpose-h"
            else cfg.people.pose: cfg.people.pose_assets()["pose"],
        }
        if cfg.ecpose is None
        else {"ecpose": cfg.ecpose.checkpoint}
    )
    event_checkpoint = (
        None if cfg.event_detection is None else cfg.event_detection.checkpoint
    )
    return {
        **(
            {"court": cfg.court_kp.checkpoint}
            if cfg.direct_annotation is None and cfg.video_court is None
            else {}
        ),
        **(
            {"ball": cfg.ball_detection.checkpoint}
            if cfg.ball_detection is not None and not cfg.omit_ball_components
            else {}
        ),
        **(
            {"ball_event_refiner": event_checkpoint}
            if event_checkpoint is not None
            else {}
        ),
        **(person_assets if people else {}),
        **(
            {"association_encoder": cfg.association_encoder_weights}
            if people and cfg.association_encoder_weights is not None
            else {}
        ),
        **(
            {
                "tracking_encoder": cfg.tracking_encoder_weights,
                "aflink": cfg.aflink_checkpoint,
            }
            if people
            else {}
        ),
        **(body_assets if body else {}),
    }


def _person_runtime_identity(
    runtime: DinoDetectorRuntimeConfig
    | ViTPoseRuntimeConfig
    | RFDetrRuntimeConfig
    | RTMPoseRuntimeConfig,
    device: str,
    *,
    key: str = "runtime",
) -> dict[str, Any]:
    options = json_value(runtime)
    del options["engines"]
    if options.get("batch_size") == 1 and "confidence" in options:
        del options["batch_size"]
    if runtime.precision == "fp32":
        del options["precision"]
        return {key: options}
    return {key: options, "device": device}


def bound_assets(
    cfg: PipelineRuntimeConfig, enabled: bool, paths: Mapping[str, Path]
) -> dict[str, Any]:
    return (
        {
            name: cfg.court_kp.asset_catalog.file_identity(path)
            for name, path in paths.items()
        }
        if enabled
        else {"enabled": False}
    )


def person_detection_settings(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    enabled = cfg.enabled["person_observations"]
    return {
        "detector": cfg.people.detector,
        "assets": bound_assets(cfg, enabled, cfg.people.detection_assets()),
        **_person_runtime_identity(
            cfg.people.detector_runtime, cfg.people.runtime.device
        ),
        "scope": "full_frame",
        "enabled": enabled,
        "merge_duplicates": cfg.merge_duplicate_person_boxes,
        "merge_rule": "greedy_iou_ge_0.8_score_desc_source_row_asc",
    }


def person_pose_feature_settings(
    cfg: PipelineRuntimeConfig, component: PersonPoseFeaturesModule
) -> dict[str, Any]:
    return {
        **component.cache_identity(),
        **_person_runtime_identity(cfg.people.pose_runtime, cfg.people.runtime.device),
        "assets": bound_assets(
            cfg, cfg.enabled["person_observations"], cfg.people.pose_assets()
        ),
    }


def court_detection_settings(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    court = CourtKPModule(cfg.court_kp)
    assets = court.asset_identities()
    checkpoint = assets.pop("checkpoint")
    return {
        "config": cfg.processing_settings["court_kp"],
        "model": court.model_identity(),
        "checkpoint": checkpoint,
        "external_assets": assets,
    }


def person_tracking_settings(
    cfg: PipelineRuntimeConfig, module: PersonTrackingModule
) -> dict[str, Any]:
    enabled = cfg.enabled["person_observations"]
    specs = {}
    if enabled:
        assert module.expected_pose is not None and module.expected_encoder is not None
        specs = {"pose": module.expected_pose, "encoder": module.expected_encoder}
    return {
        "profile": cfg.tracking.identity(),
        "expected_features": {
            "models": model_identities(specs, cfg.court_kp.asset_catalog.file_identity),
            "pose_preprocessing": module.pose_preprocessing,
            "appearance_preprocessing": module.appearance_preprocessing,
        },
        "assets": bound_assets(cfg, enabled, {"aflink": cfg.aflink_checkpoint}),
        "boxes": "raw_detection_rows",
        "enabled": enabled,
    }


def _gvhmr_body_assets(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    enabled = cfg.enabled["gvhmr"]
    if enabled:
        cfg.people.smpl_assets.require_files()
    return bound_assets(cfg, enabled, cfg.people.body_assets())


def hmr2_feature_settings(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    enabled = cfg.enabled["gvhmr"]
    mean_params = cfg.people.smpl_assets.hmr2_mean_params
    if enabled:
        require_smpl_asset(mean_params, "hmr2_mean_params")
    return {
        "assets": bound_assets(
            cfg,
            enabled,
            {"checkpoint": cfg.people.hmr2_checkpoint, "mean_params": mean_params},
        ),
        "runtime": {"batch_size": cfg.people.runtime.hmr2.batch_size},
        "enabled": enabled,
    }


def gvhmr_settings(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    return {
        "assets": _gvhmr_body_assets(cfg),
        "static_cam": cfg.people.runtime.static_cam,
        "enabled": cfg.enabled["gvhmr"],
    }


def body_placement_settings(cfg: PipelineRuntimeConfig) -> dict[str, Any]:
    body = (
        {"assets": _gvhmr_body_assets(cfg)}
        if cfg.fasthmr is None
        else {"recipe": cfg.recipe}
    )
    return {"config": cfg.player_placement.recorded_settings(), **body}
