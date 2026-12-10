"""Standard-family clip graphs with explicit recipe and override bindings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from src.tasks.court_side.hypothesis import PlayerCourtSideConfig
from src.tasks.person_tracking.court_linking import LinkingConfig
from src.tasks.player_association.appearance.sampling import CropSamplingConfig
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsModule
from src.tennis_scene.pipeline.components.ball.selection.candidates import (
    BallCandidateDecoder,
)
from src.tennis_scene.pipeline.components.ball.triangulation import (
    BallTriangulationModule,
)
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionModule,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentModule,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationModule,
)
from src.tennis_scene.pipeline.components.court.court_side import (
    CourtSideModule,
    PlayerCourtSideModule,
)
from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
    EventDetectionInputAssembler,
    EventDetectionModule,
)
from src.tennis_scene.pipeline.components.people.identity import (
    PLAYER_ASSOCIATION,
    PlayerAssociationModule,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesModule,
    PersonPoseFeaturesModule,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingModule,
)
from src.tennis_scene.pipeline.components.people.triangulation import (
    PlayerTriangulationModule,
)
from src.tennis_scene.pipeline.components.scene.monocular_plcs import (
    MonocularPLCSInputAssembler,
    MonocularPLCSReconstructionModule,
    SingleViewCameraAlignmentInputAssembler,
    SingleViewCameraAlignmentModule,
    SingleViewIdentityInputAssembler,
    SingleViewIdentityModule,
    SkeletonOnlyPlacementInputAssembler,
    SkeletonOnlyPlacementModule,
)
from src.tennis_scene.pipeline.components.scene.scene_assembly import (
    SceneAssemblyModule,
)
from src.tennis_scene.pipeline.contracts import (
    STANDARD_COMPONENTS,
    AssemblyContext,
    ClipSource,
)
from src.tennis_scene.pipeline.input_assembly.ball_points import (
    BallPointsInputAssembler,
)
from src.tennis_scene.pipeline.input_assembly.body import (
    BodyPlacementInputAssembler,
    BodyViewSelectionInputAssembler,
    FastHMRInputAssembler,
    GVHMRInputAssembler,
    HMR2FeaturesInputAssembler,
)
from src.tennis_scene.pipeline.input_assembly.ecpose import (
    ECPoseDetectionsAssembler,
    ECPoseFeaturesAssembler,
)
from src.tennis_scene.pipeline.input_assembly.preprocessing import (
    BallDetectionInputAssembler,
    CourtCalibrationInputAssembler,
    CourtDetectionInputAssembler,
    PersonAppearanceFeaturesInputAssembler,
    PersonDetectionInputAssembler,
    PersonPoseFeaturesInputAssembler,
    PersonTrackingInputAssembler,
    PlayerSelectionInputAssembler,
    PoseEstimationInputAssembler,
)
from src.tennis_scene.pipeline.input_assembly.reconstruction import (
    BallTriangulationInputAssembler,
    CameraAlignmentInputAssembler,
    CourtSideInputAssembler,
    PlayerAssociationInputAssembler,
    PlayerCourtSideInputAssembler,
    PlayerTriangulationInputAssembler,
)
from src.tennis_scene.pipeline.input_assembly.scene import SceneAssemblyInputAssembler
from src.tennis_scene.pipeline.provenance.appearance_media import (
    APPEARANCE_MEDIA,
    appearance_media_identity,
)
from src.tennis_scene.pipeline.recipes.assets import (
    body_placement_settings,
    bound_assets,
    court_detection_settings,
    declared_model_identities,
    gvhmr_settings,
    hmr2_feature_settings,
    person_detection_settings,
    person_pose_feature_settings,
    person_tracking_settings,
    standard_model_components,
)
from src.tennis_scene.pipeline.recipes.registry import (
    ECPOSE_RECIPE,
    FASTHMR_RECIPE,
    STANDARD_RECIPE,
    RecipeName,
)
from src.tennis_scene.pipeline.runtime.execution_plan import ComponentNode
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    model_identities,
)
from src.tennis_scene.pipeline.video_court.component import (
    SharedCourtAssembler,
    SharedCourtModule,
)
from src.tennis_scene.pipeline.video_court.diagnostics import drift_identity
from src.tennis_scene.pipeline.video_court.store import VideoCourtArtifact
from src.tennis_scene.pipeline.video_court_side.artifact import VideoCourtSideArtifact
from src.tennis_scene.pipeline.video_court_side.component import SharedCourtSideModule
from src.tennis_scene.pipeline.video_court_side.prepare import (
    verify_prepared_court_side,
)
from src.utils.configuration import PathRole
from src.utils.io import json_value

if TYPE_CHECKING:
    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig

_SCENE_ASSEMBLY = "scene_assembly"


def binds_appearance_media(cfg: PipelineRuntimeConfig, overrides: Mapping[str, Any]) -> bool:
    if PLAYER_ASSOCIATION in overrides:
        module = overrides[PLAYER_ASSOCIATION]
        return (isinstance(module, PlayerAssociationModule) and module.enabled
                and module.reuse_clip_embeddings and module.encoder is not None)
    return (cfg.enabled["person_observations"] and cfg.reuse_clip_embeddings
            and cfg.player_association.appearance is not None)


def component_override_identity(cfg: PipelineRuntimeConfig, component: Any) -> dict[str, Any]:
    """An injected implementation must declare its models or explicit settings.

    ModelSpec covers effective model settings; additional processing knobs can
    be bound with cache_identity(). Stateless non-inference implementations use
    that method too. A class name alone never authorizes artifact reuse.
    """
    specs = component.model_specs() if isinstance(component, InferenceComponent) else {}
    identity = getattr(component, 'cache_identity', None)
    settings = identity() if callable(identity) else None
    if (not specs and settings is None) or (settings is not None and not isinstance(settings, Mapping)):
        raise ValueError('Injected component needs ModelSpec declarations or an explicit mapping from cache_identity()')
    return {'override': f'{type(component).__module__}.{type(component).__qualname__}',
        'models': model_identities(specs, cfg.court_kp.asset_catalog.file_identity),
        'settings': {} if settings is None else json_value(settings)}


def validate_override_names(overrides: Mapping[str, Any], recipe: RecipeName = STANDARD_RECIPE) -> None:
    stages = set(STANDARD_COMPONENTS)
    if recipe == FASTHMR_RECIPE:
        stages.difference_update(("hmr2_features", "gvhmr"))
        stages.add(FASTHMR_RECIPE)
    if recipe == ECPOSE_RECIPE:
        stages.add(ECPOSE_RECIPE)
    unknown = {name for name in overrides if name.split('/')[0] not in stages}
    if unknown:
        raise ValueError(f'Unknown component override: {sorted(unknown)}')


def check_shared_side_execution(cfg: PipelineRuntimeConfig, overrides: Mapping[str, Any] | None) -> None:
    if cfg.video_court_side is None:
        return
    if cfg.direct_annotation is not None:
        raise ValueError("court_side.mode=video_shared is incompatible with direct_annotation and publication-only resume")
    if overrides is not None and "court_side" in overrides:
        raise ValueError("A court_side override is incompatible with court_side.mode=video_shared")


def standard_scene_node(cfg: PipelineRuntimeConfig) -> str:
    """Declare the scene output of the selected standard-family graph."""
    return EVENT_DETECTION if cfg.event_detection is not None else _SCENE_ASSEMBLY


def standard_definition(cfg: PipelineRuntimeConfig, source: ClipSource, *, code_identity: str,
                        overrides: dict[str, Any] | None = None, video_court: VideoCourtArtifact | None = None,
                        video_court_side: VideoCourtSideArtifact | None = None,
                        observations_only: bool = False) -> tuple[ComponentNode, ...]:
    """Overrides select implementations through the same declarations, including tests.

    ``settings`` of a standard component are built lazily so that asset
    identities (which require every enabled asset to exist) are computed only
    for components that are not overridden.
    An observations-only plan stops at court calibration and raw person features.
    """
    ids = source.camera_ids
    overrides = {} if overrides is None else overrides
    include_ball = not cfg.omit_ball_components
    if observations_only and include_ball:
        raise ValueError("Court and person observations require ball detection to be omitted")
    if not observations_only and not include_ball and cfg.court_side_evidence == "ball":
        raise ValueError("A ball-based court side requires ball observations in a complete standard plan")
    validate_override_names(overrides, cfg.recipe)
    check_shared_side_execution(cfg, overrides)
    if (cfg.video_court is None) != (video_court is None):
        raise ValueError('Shared court must be prepared explicitly before building the clip plan')
    if video_court is not None:
        video_court.bind(source)
        requested_drift = None if cfg.video_court_drift is None else cfg.video_court_drift.digest
        if drift_identity(video_court).get('artifact_digest') != requested_drift:
            raise ValueError('Execution plan drift artifact disagrees with explicit configuration')
    if (cfg.video_court_side is None) != (video_court_side is None):
        raise ValueError("Shared court side must be prepared before building the clip plan")
    if video_court_side is not None:
        if cfg.video_court_side is None or cfg.video_court is None or video_court is None:
            raise ValueError("Shared court side requires shared calibration")
        if ((cfg.video_court_side.dataset_id, cfg.video_court_side.video_id)
                != (video_court.manifest["dataset_id"], video_court.manifest["video_id"])
                or cfg.video_court.action == "load" and cfg.video_court.artifact_digest != video_court.digest):
            raise ValueError("Execution plan court disagrees with the configured shared side scope/geometry")
        verify_prepared_court_side(video_court_side, cfg.video_court_side, cfg.resolver, code_identity=code_identity)
        video_court_side.check_settings(video_court, cfg.court_side, cfg.sampling_max_frames, court_policy=cfg.video_court_unobservable_policy)
        if source.clip_id not in video_court_side.clips:
            raise ValueError("Clip is missing from the shared court side artifact")
    nodes: list[ComponentNode] = []
    components = standard_model_components(cfg, ids)
    appearance_media = appearance_media_identity(ids, source.paths) if binds_appearance_media(cfg, overrides) else None
    decoders = {} if appearance_media is None else appearance_media["decoders"]

    bind_assets = partial(bound_assets, cfg)

    def add(name: str, component: Any, assembler: Any, bindings: dict[str, str], settings: Callable[[], Any],
            *, camera: str | None = None, require_component: Callable[[], None] | None = None,
            after_components: tuple[str, ...] = (), component_origin_only: bool = False) -> None:
        stage = name.split("/")[0]
        resolved: dict[str, Any]
        if name in overrides:
            component = overrides[name]
            resolved = component_override_identity(cfg, component)
        elif cfg.direct_annotation is not None and stage in {"court_detection", "ball_detection"}:
            resolved = {"input": "fixed_geometry" if stage == "court_detection" else "saved_video_ball_annotation_v3"}
        else:
            resolved = settings()
            if isinstance(component, InferenceComponent):
                resolved = {**resolved, "models": declared_model_identities(cfg, stage, component)}
        if appearance_media is not None and stage in {"person_appearance_features", PLAYER_ASSOCIATION}:
            resolved[APPEARANCE_MEDIA] = {**appearance_media, "decoders": decoders if camera is None else {camera: decoders[camera]}}
        mode = "load" if cfg.cache_source == "load" else cfg.component_sources[stage]
        nodes.append(ComponentNode(name, component, component.io, assembler, bindings,
            AssemblyContext(source, camera), json_value(resolved), code_identity, mode, require_component=require_component,
            after_components=after_components, component_origin_only=component_origin_only))

    people_enabled = cfg.enabled["person_observations"]
    selection = LinkingConfig(max_candidates=cfg.max_tracks_per_camera)
    association = cfg.player_association
    weights = cfg.association_encoder_weights
    encoder_name = None if association.appearance is None else association.appearance.encoder
    sampling = CropSamplingConfig()
    encoder = components["player_association"].encoder
    body_enabled = cfg.enabled["gvhmr"]
    tracking_encoder = components["person_appearance_features"].encoder
    encoder_assets = {} if encoder is None else {"encoder" if name == "checkpoint" else name: path for name, path in encoder.weights.items()}

    def shared_settings(camera_id: str) -> dict[str, Any]:
        assert video_court is not None
        return {'mode': 'video_shared', 'camera_artifact_digest': video_court.camera_digest(camera_id),
                'unobservable_policy': cfg.video_court_unobservable_policy,
                'drift_artifact_digest': drift_identity(video_court).get('camera_digests', {}).get(camera_id)}

    def recipe_settings() -> dict[str, str]:
        return {"recipe": cfg.recipe}

    def add_people_observation_nodes(camera: str) -> None:
        detection_node = f"person_detection/{camera}"
        pose_node = f"person_pose_features/{camera}"
        if cfg.ecpose is not None:
            # Both standard output stages consume the same joint inference.
            joint_node = f"{ECPOSE_RECIPE}/{camera}"
            add(joint_node, components[ECPOSE_RECIPE], PersonDetectionInputAssembler(),
                {}, recipe_settings, camera=camera, component_origin_only=True)
            add(detection_node, components["person_detection"], ECPoseDetectionsAssembler(),
                {"joint": joint_node}, recipe_settings, camera=camera, component_origin_only=True)
            add(pose_node, components["person_pose_features"], ECPoseFeaturesAssembler(),
                {"joint": joint_node, "detections": detection_node}, recipe_settings,
                camera=camera, component_origin_only=True)
            return

        add(detection_node, components["person_detection"], PersonDetectionInputAssembler(),
            {}, partial(person_detection_settings, cfg), camera=camera,
            component_origin_only=cfg.people.uses_alternative_models)
        add(pose_node, components["person_pose_features"], PersonPoseFeaturesInputAssembler(),
            {"detections": detection_node},
            partial(person_pose_feature_settings, cfg, components["person_pose_features"]),
            camera=camera, after_components=("person_detection",),
            component_origin_only=cfg.people.uses_alternative_models)

    def add_body_recovery_nodes() -> str:
        # The selected recovery stage supplies the recovered port of placement.
        selection_binding = {"selection": "body_view_selection"}
        if cfg.fasthmr is not None:
            recovery_node: str = FASTHMR_RECIPE
            add(recovery_node, components[recovery_node], FastHMRInputAssembler(),
                selection_binding, recipe_settings, component_origin_only=True)
            return recovery_node

        add("hmr2_features", components["hmr2_features"], HMR2FeaturesInputAssembler(),
            selection_binding, partial(hmr2_feature_settings, cfg))
        add("gvhmr", components["gvhmr"], GVHMRInputAssembler(),
            {**selection_binding, "features": "hmr2_features"}, partial(gvhmr_settings, cfg))
        return "gvhmr"

    for camera in ids:
        if video_court is None:
            add(f"court_detection/{camera}", components["court_detection"], CourtDetectionInputAssembler(), {},
                partial(court_detection_settings, cfg), camera=camera)
        else:
            add(f"court_detection/{camera}", SharedCourtModule(cfg.video_court_unobservable_policy), SharedCourtAssembler(video_court), {},
                partial(shared_settings, camera), camera=camera)
    if include_ball and not cfg.enabled["ball_detection"] and cfg.cache_source != "load":
        if cfg.component_sources["court_side"] != "load" and "court_side" not in overrides:
            raise ValueError("court_side decides sides from the ball alone; it requires ball_detection.enabled or execution.court_side=load")
        if any(cfg.component_sources[key] != "load" for key in ("ball_detection", "ball_points")):
            raise ValueError("Disabled ball detection requires explicit load for the detector/point chain")
    ball_config = cfg.ball_detection
    ball_points = BallPointsModule(cfg.ball_smoothing, selection=cfg.ball_points)
    points_input = BallPointsInputAssembler(
        decoder=None if ball_config is None else BallCandidateDecoder(ball_config.score_threshold, ball_config.subpixel_refine),
    )
    for camera in ids if include_ball else ():
        if ball_config is None and cfg.ball_method != "gpt_annotation":
            raise ValueError("Model ball detection requires its model configuration")
        detector = components["ball_detection"]
        add(f"ball_detection/{camera}", detector,
            BallDetectionInputAssembler(), {},
            lambda: {"config": cfg.processing_settings["ball_detection"],
                     "checkpoint": cfg.court_kp.asset_catalog.file_identity(ball_config.checkpoint) if ball_config is not None else None}, camera=camera)
        add(f"ball_points/{camera}", ball_points, points_input,
            {"detections": f"ball_detection/{camera}"},
            lambda: {**cfg.ball_points.identity(), "smoothing": cfg.ball_smoothing, "decoder": points_input.decoder},
            camera=camera)
    add("court_calibration", CourtCalibrationModule(ids, cfg.camera_geometry, roi_margins=cfg.person_roi_margins,
        court_schema_version=3 if video_court is not None else 2), CourtCalibrationInputAssembler(),
        {c: f"court_detection/{c}" for c in ids}, lambda: {"geometry": cfg.camera_geometry, "roi": cfg.person_roi_margins, "enabled": people_enabled})
    for camera in ids:
        add_people_observation_nodes(camera)
        add(f"person_appearance_features/{camera}", components["person_appearance_features"],
            PersonAppearanceFeaturesInputAssembler(expected_decoder=decoders.get(camera)), {"detections": f"person_detection/{camera}"},
            lambda: {**components['person_appearance_features'].cache_identity(), "encoder": cfg.tracking.encoder,
                "assets": bind_assets(people_enabled, {} if tracking_encoder is None else dict(tracking_encoder.weights)),
                "enabled": people_enabled}, camera=camera, after_components=('person_detection', 'person_pose_features'))
        if observations_only:
            continue
        pose_component = overrides.get(f'person_pose_features/{camera}', components['person_pose_features'])
        appearance_component = overrides.get(f'person_appearance_features/{camera}', components['person_appearance_features'])
        tracker = components['person_tracking']
        if isinstance(pose_component, PersonPoseFeaturesModule) and isinstance(appearance_component, PersonAppearanceFeaturesModule):
            tracker = PersonTrackingModule(cfg.tracking, aflink_checkpoint=cfg.aflink_checkpoint, enabled=people_enabled,
                expected_pose=pose_component.model_specs().get('pose'), expected_encoder=appearance_component.model_specs().get('encoder'),
                pose_preprocessing=pose_component.cache_identity(), appearance_preprocessing=appearance_component.preprocessing_settings())
        add(f"person_tracking/{camera}", tracker, PersonTrackingInputAssembler(),
            {"detections": f"person_detection/{camera}", "poses": f"person_pose_features/{camera}",
             "appearance": f"person_appearance_features/{camera}"}, partial(person_tracking_settings, cfg, tracker), camera=camera)
        add(f"player_selection/{camera}", components["player_selection"],
            PlayerSelectionInputAssembler(), {"tracks": f"person_tracking/{camera}", "calibration": "court_calibration"},
            lambda: {"rule": selection, "footpoints": association.footpoints, "sampling": sampling, "encoder": encoder_name,
                "enabled": people_enabled, "assets": bind_assets(people_enabled and weights is not None,
                    encoder_assets)}, camera=camera)
        add(f"pose_estimation/{camera}", components["pose_estimation"], PoseEstimationInputAssembler(),
            {"selection": f"player_selection/{camera}"}, lambda: components['pose_estimation'].cache_identity(), camera=camera)
    if observations_only:
        return tuple(nodes)
    poses = {f"pose_{c}": f"pose_estimation/{c}" for c in ids}
    balls = {f"ball_{c}": f"ball_points/{c}" for c in ids} if include_ball else {}
    tracks = {f"tracks_{c}": f"player_selection/{c}" for c in ids}
    observations = {"calibration": "court_calibration", **poses}
    side_module: CourtSideModule | PlayerCourtSideModule | SharedCourtSideModule
    side_assembler: CourtSideInputAssembler | PlayerCourtSideInputAssembler
    if isinstance(cfg.court_side, PlayerCourtSideConfig):
        side_assembler, side_observations = PlayerCourtSideInputAssembler(), tracks
    else:
        side_assembler, side_observations = CourtSideInputAssembler(0.0), balls
    require_side = None
    side_settings: dict[str, Any]
    if video_court_side is not None:
        assert video_court is not None
        side_module = SharedCourtSideModule(ids, video_court_side, video_court, cfg.court_side_unobservable_policy,
                                           court_policy=cfg.video_court_unobservable_policy)
        require_side = partial(side_module.require_clip, source.clip_id)
        side_settings = video_court_side.node_settings(source.clip_id, cfg.court_side_unobservable_policy, cfg.video_court_unobservable_policy)
    elif isinstance(cfg.court_side, PlayerCourtSideConfig):
        side_module = PlayerCourtSideModule(ids, cfg.court_side, max_frames=cfg.sampling_max_frames)
        side_settings = {"evidence": "player", "config": cfg.court_side, "max_frames": cfg.sampling_max_frames}
    else:
        side_module = CourtSideModule(ids, cfg.court_side, max_frames=cfg.sampling_max_frames)
        side_settings = {"config": cfg.court_side, "max_frames": cfg.sampling_max_frames, "ball_threshold": 0.0}
    add("court_side", side_module, side_assembler, {"calibration": "court_calibration", **side_observations},
        lambda: side_settings, require_component=require_side)
    association_component = overrides.get(PLAYER_ASSOCIATION, components[PLAYER_ASSOCIATION])
    if isinstance(association_component, SingleViewIdentityModule):
        association_assembler: Any = SingleViewIdentityInputAssembler(
            association_component.camera_id
        )
        association_bindings = {
            "calibration": "court_calibration",
            f"pose_{association_component.camera_id}": f"pose_estimation/{association_component.camera_id}",
        }
    else:
        reuse_clip_embeddings = isinstance(association_component, PlayerAssociationModule) and association_component.reuse_clip_embeddings
        association_assembler = PlayerAssociationInputAssembler(reuse_clip_embeddings, expected_decoders=decoders)
        association_bindings = {"calibration": "court_calibration", "side": "court_side", **tracks}
        if reuse_clip_embeddings:
            association_bindings.update({f"detections_{c}": f"person_detection/{c}" for c in ids})
            association_bindings.update({f"appearance_{c}": f"person_appearance_features/{c}" for c in ids})
    add(PLAYER_ASSOCIATION, components[PLAYER_ASSOCIATION], association_assembler,
        association_bindings, lambda: {**components[PLAYER_ASSOCIATION].cache_identity(),
                                       "assets": bind_assets(people_enabled and weights is not None, encoder_assets)})
    identified = {**observations, "identities": "player_association"}
    ball_threshold = 0.0 if include_ball else None
    alignment_override = overrides.get("camera_alignment")
    if isinstance(alignment_override, SingleViewCameraAlignmentModule):
        alignment_assembler: Any = SingleViewCameraAlignmentInputAssembler()
        alignment_bindings: dict[str, str] = {"calibration": "court_calibration"}
    else:
        alignment_assembler = CameraAlignmentInputAssembler(cfg.human_vis_threshold, ball_threshold)
        alignment_bindings = {**identified, **balls, "side": "court_side"}
    add("camera_alignment", CameraAlignmentModule(ids, cfg.camera_geometry, player_reprojection_px=cfg.player_reprojection_px,
        ball_reprojection_px=cfg.ball_reprojection_px, joint_confidence=cfg.joint_confidence, max_frames=cfg.sampling_max_frames,
        include_ball=include_ball),
        alignment_assembler, alignment_bindings,
        lambda: {"config": cfg.camera_geometry, "player_reprojection": cfg.player_reprojection_px, "ball_reprojection": cfg.ball_reprojection_px,
         "joint_confidence": cfg.joint_confidence, "visibility": cfg.human_vis_threshold, "max_frames": cfg.sampling_max_frames, "ball_threshold": ball_threshold})
    reconstructed = {**identified, "alignment": "camera_alignment"}
    player_tri_assembler: Any = (
        MonocularPLCSInputAssembler(cfg.human_vis_threshold)
        if isinstance(overrides.get("player_triangulation"), MonocularPLCSReconstructionModule)
        else PlayerTriangulationInputAssembler(cfg.human_vis_threshold)
    )
    add("player_triangulation", PlayerTriangulationModule(ids, reprojection_px=cfg.player_reprojection_px,
        joint_confidence=cfg.joint_confidence, enabled=cfg.enabled["player_reconstruction"]),
        player_tri_assembler, reconstructed, lambda: {
            "enabled": cfg.enabled["player_reconstruction"],
            "reprojection_px": cfg.player_reprojection_px,
            "joint_confidence": cfg.joint_confidence,
            "visibility": cfg.human_vis_threshold,
        })
    if include_ball:
        add("ball_triangulation", BallTriangulationModule(ids, reprojection_px=cfg.ball_reprojection_px,
            min_frames=cfg.ball_min_frames, enabled=cfg.enabled["ball_reconstruction"]),
            BallTriangulationInputAssembler(0.0), {"alignment": "camera_alignment", "calibration": "court_calibration", **balls},
            lambda: {"config": cfg.processing_settings["ball_reconstruction"], "threshold": 0.0})
    add("body_view_selection", BodyViewSelectionModule(ids, max_frames=cfg.sampling_max_frames, enabled=body_enabled),
        BodyViewSelectionInputAssembler(cfg.human_vis_threshold), reconstructed,
        lambda: {"policy": "coverage_confidence_camera_id", "visibility": cfg.human_vis_threshold, "max_frames": cfg.sampling_max_frames, "enabled": body_enabled})
    recovery = add_body_recovery_nodes()
    if isinstance(overrides.get("body_placement"), SkeletonOnlyPlacementModule):
        placement_assembler: Any = SkeletonOnlyPlacementInputAssembler()
        placement_bindings: dict[str, str] = {"skeleton": "player_triangulation"}
    else:
        placement_assembler = BodyPlacementInputAssembler(cfg.human_vis_threshold)
        placement_bindings = {**reconstructed, "skeleton": "player_triangulation", "recovered": recovery}
    add("body_placement", components["body_placement"], placement_assembler, placement_bindings,
        partial(body_placement_settings, cfg))
    add(_SCENE_ASSEMBLY, SceneAssemblyModule(ids, require_people=cfg.enabled["player_reconstruction"],
        require_ball=cfg.enabled["ball_reconstruction"], require_body=body_enabled, include_ball=include_ball),
        SceneAssemblyInputAssembler(cfg.human_vis_threshold, include_ball=include_ball),
        {**reconstructed, "skeleton": "player_triangulation", "placement": "body_placement",
         **({"ball": "ball_triangulation"} if include_ball else {})}, lambda: {"enabled": cfg.enabled})
    if cfg.event_detection is not None:
        events = EventDetectionModule(cfg.event_detection, source.clip_id)
        add(EVENT_DETECTION, events, EventDetectionInputAssembler(), {"scene": _SCENE_ASSEMBLY},
            events.cache_identity, require_component=None if EVENT_DETECTION in overrides else events.require_inputs,
            component_origin_only=True)
    if cfg.player_identity_linking is not None:
        from src.tennis_scene.pipeline.components.people.player_identity_features import (
            CLIP_IDENTITY_SAMPLING,
            IDENTITY_FEATURES_NODE,
            CachedClipIdentityFeatures,
            IdentityFeaturesAssembler,
        )
        from src.tennis_scene.player_identity.linking_config import CLIP_CACHED

        scene_node = standard_scene_node(cfg)
        scene_version = next(node.io.version for node in nodes if node.name == scene_node)
        requires_detail = cfg.event_detection is not None and cfg.event_detection.method == "annotation"
        if scene_version not in (3, 4) or (requires_detail and scene_version != 4):
            raise ValueError("player_identity_linking requires v3 rule/refiner events or v4 detailed annotation events")
        cached = cfg.player_identity_linking.encoder == CLIP_CACHED
        observation_version = next(node.io.version for node in nodes if node.name == _SCENE_ASSEMBLY)
        identity_features: Any
        if cached:
            identity_features = CachedClipIdentityFeatures(ids, observation_version)
            sampling = CLIP_IDENTITY_SAMPLING
        else:
            from src.tennis_scene.pipeline.components.people.kpr_identity_features import (
                KPR_CHECKPOINT,
                KPR_IDENTITY_SAMPLING,
                KprIdentityFeatures,
            )

            identity_features = KprIdentityFeatures(ids, observation_version,
                checkpoint=cfg.resolver.resolve(PathRole.CHECKPOINT, KPR_CHECKPOINT), device=cfg.device,
                feature_config=cfg.tracking.features)
            sampling = KPR_IDENTITY_SAMPLING
        feature_bindings = {"scene": _SCENE_ASSEMBLY, "identities": PLAYER_ASSOCIATION, **tracks}
        for camera in ids:
            feature_bindings[f"detections_{camera}"] = f"person_detection/{camera}"
            feature_bindings[f"poses_{camera}"] = f"person_pose_features/{camera}"
            if cached:
                feature_bindings[f"appearance_{camera}"] = f"person_appearance_features/{camera}"
        feature_settings: dict[str, Any] = {"encoder": cfg.player_identity_linking.encoder, "sampling": sampling}
        if not cached:
            feature_settings["models"] = declared_model_identities(cfg, IDENTITY_FEATURES_NODE, identity_features)
        nodes.append(ComponentNode(
            IDENTITY_FEATURES_NODE, identity_features, identity_features.io, IdentityFeaturesAssembler(cached),
            feature_bindings, AssemblyContext(source), json_value(feature_settings), code_identity,
            "execute" if cached else cfg.cache_source, component_origin_only=True,
        ))
    unknown = set(overrides) - {node.name for node in nodes}
    if unknown:
        raise ValueError(f'Unknown component override: {sorted(unknown)}')
    return tuple(nodes)
