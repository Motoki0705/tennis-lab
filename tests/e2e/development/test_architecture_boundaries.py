"""Repository-wide architecture policy checks after the canonical scene migration."""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
from collections import Counter, deque
from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar, cast

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TENNIS_SCENE_ROOT = REPOSITORY_ROOT / "src/tennis_scene"
TENNIS_SCENE_MODULE = "src.tennis_scene"
BoundaryIdentityT = TypeVar("BoundaryIdentityT", bound=Hashable)
BASE_REVISION = "4a307dbdfaafa16229347bf29c29ae027998a363"
CONFIG_MERGE_REVISION = "aa57e9e1d2371587765c8032680c584625745d7e"
REMOVED_MODULES = (
    "src.configuration_contracts",
    "src.configuration_validation",
    "src.tasks.ball_detection.evaluation.adapters",
    "src.tasks.ball_detection.models.discriminators.trajectory_discriminator",
    "src.tasks.ball_detection.models.input_adapter",
    "src.tasks.ball_detection.training.losses",
    "src.tasks.ball_detection.validation",
    "src.tasks.base.data.scene_chunk_manager",
    "src.tasks.base.inference.grad_mode",
    "src.tasks.base.preview",
    "src.tasks.blcs.models.components.court_ball_point_fusion",
    "src.tasks.blcs.models.components.differentiable_projection",
    "src.tasks.blcs.models.discriminators.trajectory_discriminator",
    "src.tasks.blcs.models.blcs_multiview_model",
    "src.tasks.blcs.validation",
    "src.tasks.blcs.visualization.adapters",
    "src.tasks.blcs.visualization.adapters.predict_inputs",
    "src.tasks.blcs.visualization.adapters.render_inputs",
    "src.tasks.court_detection.inference.preprocess",
    "src.tasks.court_detection.evaluation",
    "src.tasks.court_detection.evaluation.contracts",
    "src.tasks.court_detection.evaluation.homography_quality",
    "src.tasks.court_detection.evaluation.image_evidence",
    "src.tasks.court_detection.evaluation.pipeline",
    "src.tasks.court_detection.scripts.evaluate_homography_annotations",
    "src.tasks.court_detection.data.court_kp_dataset",
    "src.tasks.court_detection.data.court_line_dataset",
    "src.tasks.court_detection.data.court_seg_dataset",
    "src.tasks.plcs.utils",
    "src.tasks.plcs.utils.pose_geometry",
    "src.tasks.plcs.models.plcs_multiview_model",
    "src.tasks.plcs.models.discriminators.pose_sequence_discriminator",
    "src.tasks.plcs.validation_matrix",
    "src.tasks.plcs.visualization.adapters.predict_inputs",
    "src.tasks.slcs.data.contract",
    "src.tasks.slcs.data.contract_writer",
    "src.tasks.slcs.data.synthetic",
    "src.tennis_scene.io",
    "src.tennis_scene.utils",
    "src.tennis_scene.utils.transforms",
    "src.utils.configuration.exemption_data",
    "src.utils.configuration.migration_data",
    "src.utils.configuration.source_oracle",
    "src.utils.configuration.validation",
    "src.utils.models.components.moe",
    "src.utils.models.components.ops.moe",
    "src.utils.models.components.ops.moe._autograd",
    "src.utils.models.components.ops.moe.api",
    "src.utils.models.components.ops.moe.reference",
    "src.utils.models.components.ops.time_local",
    "src.utils.models.components.ops.time_local._autograd",
    "src.utils.models.components.ops.time_local.api",
    "src.utils.models.components.ops.time_local.layout",
    "src.utils.models.components.ops.time_local.reference",
)
SINGLE_OBJECT_REMOVED_MODULES = (
    "src.synthetic_data_generation.composition",
    "src.synthetic_data_generation.composition.contracts",
    "src.synthetic_data_generation.composition.gaussians",
    "src.synthetic_data_generation.dataset.blcs",
    "src.synthetic_data_generation.dataset.blcs.assembler",
    "src.synthetic_data_generation.dataset.blcs.ball_asset",
    "src.synthetic_data_generation.dataset.blcs.contracts",
    "src.synthetic_data_generation.dataset.blcs.diagnostics",
    "src.synthetic_data_generation.dataset.blcs.handler",
    "src.synthetic_data_generation.dataset.blcs.mesh_asset",
    "src.synthetic_data_generation.dataset.blcs.rendering",
    "src.synthetic_data_generation.dataset.blcs.rendering.mesh",
    "src.synthetic_data_generation.dataset.blcs.rendering.nht",
    "src.synthetic_data_generation.dataset.blcs.rendering.request",
    "src.synthetic_data_generation.dataset.blcs.source",
    "src.synthetic_data_generation.dataset.blcs.timeline",
    "src.synthetic_data_generation.dataset.camera_profiles",
    "src.synthetic_data_generation.dataset.plcs",
    "src.synthetic_data_generation.dataset.plcs.articulation",
    "src.synthetic_data_generation.dataset.plcs.assembler",
    "src.synthetic_data_generation.dataset.plcs.components",
    "src.synthetic_data_generation.dataset.plcs.components.avatar_asset",
    "src.synthetic_data_generation.dataset.plcs.composition",
    "src.synthetic_data_generation.dataset.plcs.coordinates",
    "src.synthetic_data_generation.dataset.plcs.diagnostics",
    "src.synthetic_data_generation.dataset.plcs.execution",
    "src.synthetic_data_generation.dataset.plcs.handler",
    "src.synthetic_data_generation.dataset.plcs.production",
    "src.synthetic_data_generation.dataset.plcs.rendering",
    "src.synthetic_data_generation.dataset.plcs.rendering.contracts",
    "src.synthetic_data_generation.dataset.plcs.rendering.nht",
    "src.synthetic_data_generation.dataset.plcs.smplh",
    "src.synthetic_data_generation.dataset.plcs.timeline",
    "src.synthetic_data_generation.dataset.plcs.validation",
    "src.synthetic_data_generation.rendering.foreground",
    "src.synthetic_data_generation.rendering.nht.composed",
    "src.tasks.base.data.canonical_tracking",
    "src.tasks.base.data.lifecycle_slots",
    "src.tasks.base.data.observation_tracking",
    "src.tasks.base.generate_dataset.lifecycle_audit",
    "src.tasks.base.generate_dataset.timeline_composer",
    "src.tasks.base.training.tracking_lifecycle",
    "src.tasks.base.training.tracking_lightning_module",
    "src.tasks.base.training.tracking_metrics",
    "src.tasks.blcs.axial_reference_contract",
    "src.tasks.blcs.data.observation_candidates",
    "src.tasks.blcs.data.tracking_augmentation",
    "src.tasks.blcs.data.tracking_datamodule",
    "src.tasks.blcs.data.tracking_dataset",
    "src.tasks.blcs.data.tracking_types",
    "src.tasks.blcs.evaluation",
    "src.tasks.blcs.evaluation.configuration",
    "src.tasks.blcs.evaluation.real",
    "src.tasks.blcs.generate_dataset.multi_object_scene_generator",
    "src.tasks.blcs.generate_dataset.source_api",
    "src.tasks.blcs.inference.tracking_predictor",
    "src.tasks.blcs.model_io.axial_reference",
    "src.tasks.blcs.models.blcs_model",
    "src.tasks.blcs.models.blcs_multiview_axial_reference_model",
    "src.tasks.blcs.models.blcs_track_query_model",
    "src.tasks.blcs.models.blcs_track_query_reference_model",
    "src.tasks.blcs.models.components.observation_fusion",
    "src.tasks.blcs.scripts.evaluate_real",
    "src.tasks.blcs.training.tracking_lightning_module",
    "src.tasks.blcs.training.tracking_losses",
    "src.tasks.blcs.training.tracking_matching",
    "src.tasks.blcs.training.tracking_metrics",
    "src.tasks.blcs.training.tracking_position",
    "src.tasks.blcs.visualization.inference.tracking",
    "src.tasks.plcs.axial_reference_contract",
    "src.tasks.plcs.data.augmentation.residual",
    "src.tasks.plcs.data.residual_datamodule",
    "src.tasks.plcs.data.residual_dataset",
    "src.tasks.plcs.data.residual_types",
    "src.tasks.plcs.data.tracking_augmentation",
    "src.tasks.plcs.data.tracking_datamodule",
    "src.tasks.plcs.data.tracking_dataset",
    "src.tasks.plcs.data.tracking_types",
    "src.tasks.plcs.generate_dataset.multi_object_scene_generator",
    "src.tasks.plcs.geometry.footpoint",
    "src.tasks.plcs.geometry.residual_features",
    "src.tasks.plcs.inference.residual_clip_io",
    "src.tasks.plcs.inference.residual_predictor",
    "src.tasks.plcs.inference.tracking_predictor",
    "src.tasks.plcs.model_io.axial_reference",
    "src.tasks.plcs.model_io.residual_checkpoint",
    "src.tasks.plcs.model_io.residual_contracts",
    "src.tasks.plcs.model_io.track_query_reference_checkpoint",
    "src.tasks.plcs.models.plcs_model",
    "src.tasks.plcs.models.plcs_multiview_axial_camtoken_model",
    "src.tasks.plcs.models.plcs_multiview_axial_foot_residual_model",
    "src.tasks.plcs.models.plcs_multiview_axial_reference_model",
    "src.tasks.plcs.models.plcs_multiview_axial_split_model",
    "src.tasks.plcs.models.plcs_track_query_model",
    "src.tasks.plcs.models.plcs_track_query_reference_model",
    "src.tasks.plcs.models.triangulation_residual",
    "src.tasks.plcs.motion.extraction_config",
    "src.tasks.plcs.motion.gvhmr_extraction",
    "src.tasks.plcs.motion.sources.gvhmr",
    "src.tasks.plcs.scripts.extract_gvhmr_motions",
    "src.tasks.plcs.scripts.infer_triangulation_residual",
    "src.tasks.plcs.scripts.migrate_residual_checkpoint",
    "src.tasks.plcs.scripts.train_triangulation_residual",
    "src.tasks.plcs.training.residual_lightning_module",
    "src.tasks.plcs.training.residual_losses",
    "src.tasks.plcs.training.residual_metrics",
    "src.tasks.plcs.training.tracking_lightning_module",
    "src.tasks.plcs.training.tracking_losses",
    "src.tasks.plcs.training.tracking_matching",
    "src.tasks.plcs.training.tracking_metrics",
    "src.tasks.plcs.visualization.adapters.residual",
    "src.tasks.plcs.visualization.inference.tracking",
    "src.tasks.plcs.visualization.rendering.residual_comparison",
)

PERSON_TRACKING_REMOVED_MODULES = (
    # Removed detector/tracker comparisons and the single-camera demo have no shims.
    "src.submodules.models.tracker.dino_tracker",
    "src.submodules.models.tracker.yolo_tracker",
    "src.submodules.scripts.demo_gvhmr",
    "src.tasks.person_tracking.all_person",
    "src.tasks.person_tracking.botsort_pose",
)

CLEANUP_4875_TRACKING_REMOVED_MODULES = (
    # #4875: the #964 tracker/selection/detector-source comparison retired without replacement.
    "src.tasks.person_tracking.appearance_cache",
    "src.tasks.person_tracking.court_candidates",
    "src.tasks.person_tracking.court_consistency",
    "src.tasks.person_tracking.deep_ocsort_pose",
    "src.tasks.person_tracking.deep_ocsort_vendor",
    "src.tasks.person_tracking.deep_ocsort_vendor.affinity",
    "src.tasks.person_tracking.deep_ocsort_vendor.kalmanfilter",
    "src.tasks.person_tracking.deep_ocsort_vendor.track",
    "src.tasks.person_tracking.evaluation",
    "src.tasks.person_tracking.methods",
    "src.tasks.person_tracking.part_archive",
    "src.tasks.person_tracking.selection_burden",
    "src.tasks.person_tracking.selection_diagnosis",
    "src.tasks.person_tracking.selection_metrics",
    "src.tasks.person_tracking.selection_report",
    "src.tasks.player_association.calibration",
    "src.tasks.player_association.calibration.fitting",
    "src.tasks.player_association.calibration.samples",
    "src.tasks.player_association.calibration.validation",
    "src.tasks.player_detection.evaluation.disagreements",
    "src.tasks.player_detection.evaluation.far_archive",
    "src.tasks.player_detection.evaluation.far_player",
    "src.tasks.player_detection.evaluation.far_report",
    "src.tasks.player_detection.evaluation.fullframe_sources",
    "src.tasks.player_detection.evaluation.partial_labels",
    "src.tasks.player_detection.evaluation.person_sources",
)

CLEANUP_4875_SLCS_REMOVED_MODULES = (
    # #4875: the parked SLCS task (last run 2026-09-27) retired; its record stays in knowledge/.
    "src.tasks.slcs",
    "src.tasks.slcs.configuration",
    "src.tasks.slcs.data",
    "src.tasks.slcs.data.annotation",
    "src.tasks.slcs.data.augmentation",
    "src.tasks.slcs.data.datamodule",
    "src.tasks.slcs.data.dataset",
    "src.tasks.slcs.data.dino_precompute",
    "src.tasks.slcs.data.dino_tokens",
    "src.tasks.slcs.data.quality",
    "src.tasks.slcs.data.sampling",
    "src.tasks.slcs.data.splits",
    "src.tasks.slcs.data.types",
    "src.tasks.slcs.data.windows",
    "src.tasks.slcs.evaluation",
    "src.tasks.slcs.evaluation.ball_baseline",
    "src.tasks.slcs.evaluation.comparison",
    "src.tasks.slcs.evaluation.conditions",
    "src.tasks.slcs.evaluation.evaluate",
    "src.tasks.slcs.evaluation.motion",
    "src.tasks.slcs.evaluation.run_evaluation",
    "src.tasks.slcs.generate_dataset",
    "src.tasks.slcs.generate_dataset.preparation",
    "src.tasks.slcs.inference",
    "src.tasks.slcs.inference.predictor",
    "src.tasks.slcs.model_io",
    "src.tasks.slcs.model_io.adapter",
    "src.tasks.slcs.model_io.contracts",
    "src.tasks.slcs.model_io.factory",
    "src.tasks.slcs.model_io.frame_tokens",
    "src.tasks.slcs.models",
    "src.tasks.slcs.models.components",
    "src.tasks.slcs.models.components.dino_adapter",
    "src.tasks.slcs.models.components.heads",
    "src.tasks.slcs.models.components.missing_ball_context",
    "src.tasks.slcs.models.components.missing_ball_one_sided_context",
    "src.tasks.slcs.models.components.missing_ball_temporal_context",
    "src.tasks.slcs.models.components.padding",
    "src.tasks.slcs.models.slcs_model",
    "src.tasks.slcs.scripts",
    "src.tasks.slcs.scripts._paths",
    "src.tasks.slcs.scripts.analyze_predictions",
    "src.tasks.slcs.scripts.evaluate",
    "src.tasks.slcs.scripts.evaluate_run",
    "src.tasks.slcs.scripts.generate_dataset",
    "src.tasks.slcs.scripts.make_splits",
    "src.tasks.slcs.scripts.precompute_dino_tokens",
    "src.tasks.slcs.scripts.predict_clip",
    "src.tasks.slcs.scripts.review_dataset",
    "src.tasks.slcs.scripts.train",
    "src.tasks.slcs.training",
    "src.tasks.slcs.training.lightning_module",
    "src.tasks.slcs.training.losses",
    "src.tasks.slcs.training.metrics",
    "src.tasks.slcs.training.runner",
    "src.tasks.slcs.visualization",
    "src.tasks.slcs.visualization._video",
    "src.tasks.slcs.visualization.ground_projection",
    "src.tasks.slcs.visualization.overlay_2d",
    "src.tasks.slcs.visualization.renderer_3d",
    "src.tasks.slcs.visualization.review",
    "src.tasks.slcs.visualization.review.dataset_service",
    "src.tasks.slcs.visualization.review.dataset_web",
)

CLEANUP_4875_REMOVED_MODULES = (
    # #4875: unreferenced or test-only modules removed without replacement.
    "src.synthetic_data_generation.config_validation",
    "src.synthetic_data_generation.dataset.continuity",
    "src.tasks.ball_detection.visualization.rendering.coordinate_preview",
    "src.tasks.ball_refiner_3d.generate_dataset.reprojection",
    "src.tasks.court_detection.data.augmentation",
    "src.tasks.court_detection.geometry.video_shared.consensus",
    "src.tasks.plcs.data.augmentation.persistent_pose",
    "src.tasks.plcs.motion.reproducibility",
    "src.utils.geometry.pair_triangulation",
    "src.utils.geometry.probabilistic_triangulation",
    "src.utils.geometry.probabilistic_triangulation.distributions",
    "src.utils.geometry.probabilistic_triangulation.solver",
    "src.utils.inference",
    "src.utils.inference.windowed",
    "src.utils.models.components.fixed_query_track_stage",
    "src.utils.models.embeddings.ball",
    "src.utils.models.embeddings.court",
    "src.utils.models.embeddings.player",
    "src.utils.models.kimi_delta_attention",
)

CLEANUP_4875_CSWA_REMOVED_MODULES = (
    # #4875: compressed sliding-window attention and its CUDA/Triton operators;
    # no configuration selected attention_type="cswa".
    "src.utils.models.components.compressor",
    "src.utils.models.components.cswa",
    "src.utils.models.components.ops.compressed_time_local",
    "src.utils.models.components.ops.compressed_time_local._autograd",
    "src.utils.models.components.ops.compressed_time_local._dispatcher",
    "src.utils.models.components.ops.compressed_time_local.api",
    "src.utils.models.components.ops.compressed_time_local.layout",
    "src.utils.models.components.ops.compressed_time_local.reference",
    "src.utils.models.components.ops.loader",
    "src.utils.models.components.ops.token_compressor",
    "src.utils.models.components.ops.token_compressor._triton",
    "src.utils.models.components.ops.token_compressor.api",
    "src.utils.models.components.ops.token_compressor.layout",
    "src.utils.models.components.ops.token_compressor.reference",
    # Its fixed-query padding builder lost its last model caller with the
    # BLCS/PLCS track-query models.
    "src.utils.models.multiview_padding",
)

CLEANUP_4875_RECIPES_REMOVED_MODULES = (
    # #4875: the FastHMR and ECPose alternative body recipes; no deployment or
    # pipeline configuration selected recipe=fasthmr or recipe=ecpose.
    "src.submodules.models.ecpose",
    "src.submodules.models.ecpose.inference",
    "src.submodules.models.ecpose.releases",
    "src.submodules.models.ecpose.runtime",
    "src.submodules.models.fasthmr",
    "src.submodules.models.fasthmr.assets",
    "src.submodules.models.fasthmr.inference",
    "src.submodules.models.fasthmr.upstream",
    "src.tennis_scene.pipeline.components.body.ecpose",
    "src.tennis_scene.pipeline.components.body.fasthmr",
    "src.tennis_scene.pipeline.input_assembly.ecpose",
    "src.tennis_scene.pipeline.orchestration.ecpose_artifacts",
)

PROHIBITED_SYMBOLS = frozenset(
    {
        "CLIP_MANIFEST_NAME",
        "DATASET_INDEX_NAME",
        "DatasetContractError",
        "UnsupportedFormatVersionError",
        "ClipRef",
        "CourtKPDataset",
        "CourtSegDataset",
        "CourtLineDataset",
        "CourtKeypointModelIO",
        "CourtSegModelIO",
        "CourtLineModelIO",
        "_build_track_tensor",
        "_axis_angle_to_matrix",
        "_migrate_legacy_group_embedding_keys",
        "_net_height_at_x",
        "_normalize_valid_mask",
        "_rotation_matrix_z",
        "_sort_tracks",
    }
)
# Ball detection consumes only the unified store; retired workflows have no import shims.
BALL_MDD_CONSOLIDATION_REMOVED_MODULES = (
    'src.tasks.ball_detection.training.runner',
    'src.tasks.ball_detection.data.components.augmentation',
    'src.tasks.ball_detection.data.coordinate_dataset',
    'src.tasks.ball_detection.data.coordinate_manifest',
    'src.tasks.ball_detection.data.coordinate_snapshot',
    'src.tasks.ball_detection.data.play_intervals',
    'src.tasks.ball_detection.data.play_manifest',
    'src.tasks.ball_detection.data.pose_windows',
    'src.tasks.ball_detection.data.temporal_sampling',
    'src.tasks.ball_detection.inference.checkpoint',
    'src.tasks.ball_detection.model_io.mdd',
    'src.tasks.ball_detection.models.mdd_pose.config',
    'src.tasks.ball_detection.models.mdd_pose.encoder',
    'src.tasks.ball_detection.models.mdd_pose.model',
    'src.tasks.ball_detection.models.mdd_pose.pooling',
    'src.tasks.ball_detection.models.mdd_pose.query',
    'src.tasks.ball_detection.models.mdd_pose.variants',
    'src.tasks.ball_detection.models.mdd_pretrain.config',
    'src.tasks.ball_detection.models.mdd_pretrain.efficient_blocks',
    'src.tasks.ball_detection.models.mdd_pretrain.encoder',
    'src.tasks.ball_detection.models.mdd_pretrain.model',
    'src.tasks.ball_detection.scripts.advance_cnn_campaign',
    'src.tasks.ball_detection.scripts.eval',
    'src.tasks.ball_detection.scripts.evaluate_manifest',
    'src.tasks.ball_detection.scripts.evaluate_mdd_coordinates',
    'src.tasks.ball_detection.scripts.inference_ui',
    'src.tasks.ball_detection.scripts.posttrain_mdd_query',
    'src.tasks.ball_detection.scripts.prepare_mdd_training',
    'src.tasks.ball_detection.scripts.pretrain_mdd_dpt',
    'src.tasks.ball_detection.scripts.preview_augmentation',
    'src.tasks.ball_detection.scripts.preview_heatmaps',
    'src.tasks.ball_detection.scripts.preview_posttraining_augmentation',
    'src.tasks.ball_detection.scripts.probe_mdd_posttraining',
    'src.tasks.ball_detection.scripts.profile_mdd_cnn',
    'src.tasks.ball_detection.scripts.review_dataset',
    'src.tasks.ball_detection.scripts.train_best_mdd_posttraining',
    'src.tasks.ball_detection.scripts.train_cnn_candidate',
    'src.tasks.ball_detection.scripts.train_mdd_pose',
    'src.tasks.ball_detection.training.candidate_recall',
    'src.tasks.ball_detection.training.coordinate_checkpoint',
    'src.tasks.ball_detection.training.coordinate_compilation',
    'src.tasks.ball_detection.training.coordinate_evaluation',
    'src.tasks.ball_detection.training.coordinate_images',
    'src.tasks.ball_detection.training.coordinate_preparation',
    'src.tasks.ball_detection.training.coordinate_provenance',
    'src.tasks.ball_detection.training.coordinate_runtime',
    'src.tasks.ball_detection.training.coordinate_sampling',
    'src.tasks.ball_detection.training.heatmap_pretraining.checkpoint',
    'src.tasks.ball_detection.training.heatmap_pretraining.data',
    'src.tasks.ball_detection.training.heatmap_pretraining.diagnostics',
    'src.tasks.ball_detection.training.heatmap_pretraining.evaluation',
    'src.tasks.ball_detection.training.heatmap_pretraining.objective',
    'src.tasks.ball_detection.training.heatmap_pretraining.runner',
    'src.tasks.ball_detection.training.lightning_module',
    'src.tasks.ball_detection.training.metrics',
    'src.tasks.ball_detection.training.posttraining.augmentation',
    'src.tasks.ball_detection.training.posttraining.checkpoint',
    'src.tasks.ball_detection.training.posttraining.comparison',
    'src.tasks.ball_detection.training.posttraining.evaluation',
    'src.tasks.ball_detection.training.posttraining.runner',
    'src.utils.shared_file_verification',
)

BALL_STORE_REMOVED_MODULES = (
    "src.tasks.ball_detection.models.dinov3_rope",
    "src.tasks.ball_detection.models.spatiotemporal_unet",
    "src.tasks.ball_detection.data.tracknet_datamodule",
    "src.tasks.ball_detection.data.youtube_datamodule",
    "src.tasks.ball_detection.data.mixed_tracknet_datamodule",
    "src.tasks.ball_detection.data.components.staged_sampler",
    "src.tasks.ball_detection.data.components.web",
    "src.tasks.ball_detection.data.components.web.data_access_layer",
    "src.tasks.ball_detection.data.components.web.data_access_layer.web_store",
    "src.tasks.ball_detection.data.components.web.data_access_layer.writer",
    "src.tasks.ball_detection.data.components.web.parser",
    "src.tasks.ball_detection.data.components.web.parser.ball_yolo",
    "src.tasks.ball_detection.data.components.web.parser.base",
    "src.tasks.ball_detection.data.components.web.parser.kaggle",
    "src.tasks.ball_detection.data.components.web.parser.racketvision",
    "src.tasks.ball_detection.data.components.web.parser.roboflow",
    "src.tasks.ball_detection.data.staged_datamodule",
    "src.tasks.ball_detection.data.web_datamodule",
    "src.tasks.ball_detection.generate_dataset.annotation_session",
    "src.tasks.ball_detection.generate_dataset.candidate_workflow",
    "src.tasks.ball_detection.scripts.analyze_web_bbox_ratio",
    "src.tasks.ball_detection.scripts.convert_web_dataset",
    "src.tasks.ball_detection.scripts.train_staged",
    "src.tasks.ball_detection.scripts.youtube",
    "src.tasks.ball_detection.scripts.youtube.annotate_youtube_ball",
    "src.tasks.ball_detection.scripts.youtube.clip_and_predict_youtube_dataset",
    "src.tasks.ball_detection.scripts.youtube.prepare_dinov3_ssl_images",
    "src.tasks.ball_detection.scripts.youtube.prepare_youtube_dataset",
    "src.tasks.ball_detection.training.staged_calibration",
    "src.tasks.ball_detection.training.staged_lightning_module",
    "src.tasks.ball_detection.training.staged_runner",
)
COURT_SINGLE_MODEL_REMOVED_MODULES = (
    "src.tasks.court_detection.models.encoders",
    "src.tasks.court_detection.models.decoder",
    "src.tasks.court_detection.models.hierarchical_model",
    "src.tasks.court_detection.models.transformer_encoder",
    "src.tasks.court_detection.models.dense_head",
    "src.tasks.court_detection.models.pose_head",
    "src.tasks.court_detection.scripts.train_mixed",
    "src.tasks.court_detection.scripts.preview_heatmaps",
    "src.tasks.court_detection.scripts.annotate_youtube_keypoints",
    "src.tasks.court_detection.scripts.prepare_youtube_dataset",
    "src.tasks.court_detection.generate_dataset",
    "src.tasks.court_detection.generate_dataset.annotation_session",
    "src.tasks.court_detection.data.inputs.tennis_store_migration",
    "src.tasks.court_detection.training.runner_mixed",
    "src.tasks.court_detection.training.lightning_module_mixed",
    "src.tasks.court_detection.visualization.youtube_target_preview",
)
COURT_INFERENCE_REMOVED_MODULES = (
    "src.tasks.court_detection.inference.mask_predictor",
    "src.tasks.court_detection.inference.semantic_lines",
)
# Dense Court teachers are generated in memory from sparse geometry. The old
# offline entrypoints and their disk-store helpers must not be reintroduced.
COURT_OFFLINE_TARGET_REMOVED_MODULES = (
    "src.tasks.court_detection.scripts.generate_masks",
    "src.tasks.court_detection.scripts.generate_line_masks",
    "src.tasks.court_detection.scripts.materialize_targets",
    "src.tasks.court_detection.data.target_generation.materializer",
    "src.tasks.court_detection.data.target_generation.store",
)
TENNIS_SCENE_MODULES_REPLACED_BY_PACKAGES = {
    "src.tennis_scene.configuration": (
        "blender", "human_annotation", "common", "dataset", "pipeline", "visualization",
    ),
    "src.tennis_scene.pipeline.recipes": ("registry", "assets", "standard"),
}
TENNIS_SCENE_REEXPORT_ALLOWLIST = {
    # The tracking regression imports the frozen benchmark in knowledge/runs.
    "src.tennis_scene.multiview_tracking.selection.COURT_HALF_X_M":
    "src.utils.schema.court.HALF_DOUBLES_WIDTH",
}
TENNIS_SCENE_DYNAMIC_IMPORT_ALLOWLIST: dict[tuple[str, str], str] = {}
TENNIS_SCENE_ANALYTICS_IMPORT_ALLOWLIST = {
    "ball_events.annotation": "Parse and pin the shared match event sidecar at ingest.",
    "ball_events.observations": "Shared ball and player evidence contracts.",
    "ball_events.rules": "Court-space event rules shared with point-outcome analysis.",
    "human_annotation.project": "Shared match settings and score types.",
    "human_annotation.storage": "Read-only ingestion of the saved match annotation.",
    "human_annotation.score_chain": "Match score calculation over the stored ledger.",
    "human_annotation.timeline": "Shared synchronization convention maps global time to original video frames.",
    "generate_dataset.manifest": "Stored clip metadata and inventory.",
    "pipeline.storage": "Read-only artifact formats and adopted scene references.",
    "pipeline.provenance.source_identity": "Source pinning for point-outcome provenance.",
}
TENNIS_SCENE_REMOVED_MODULES = (
    "src.tennis_scene.analytics.hitter_audit",
    "src.tennis_scene.analytics.hitter_eval",
    "src.tennis_scene.scripts.export_blender_diffusion",
    "src.tennis_scene.visualization.blender.export.diffusion",
    "src.tennis_scene.visualization.blender.export.diffusion_configuration",
    "src.tennis_scene.visualization.blender.shots.ball_diffusion",
    "src.tennis_scene.visualization.blender.shots.validate_diffusion",
    "src.tennis_scene.visualization.pose_comparison",
    "src.tennis_scene.player_motion_refinement",
    "src.tennis_scene.meiji_v6",
    "src.tennis_scene.unsegmented",
    "src.tennis_scene.unsegmented.__main__",
    "src.tennis_scene.unsegmented.ball",
    "src.tennis_scene.unsegmented.components",
    "src.tennis_scene.unsegmented.media",
    "src.tennis_scene.unsegmented.release",
    "src.tennis_scene.unsegmented.stage2",
    "src.tennis_scene.unsegmented.windows",
    "src.tennis_scene.evaluation.body_placement",
    "src.tennis_scene.blender_export",
    "src.tennis_scene.blender_export.bundle",
    "src.tennis_scene.blender_export.camera",
    "src.tennis_scene.blender_export.gaps",
    "src.tennis_scene.blender_export.pointcache",
    "src.tennis_scene.scripts.export_blender_placement",
    "src.tennis_scene.visualization.blender.export.placement",
    "src.tennis_scene.visualization.blender.export.placement_ranking",
    "src.tennis_scene.visualization.blender.shots.player_placement",
    "src.tennis_scene.visualization.blender.shots.validate_placement",
    "src.tennis_scene.scripts.export_blender_rays",
    "src.tennis_scene.visualization.blender.export.rays",
    "src.tennis_scene.visualization.blender.export.rays_configuration",
    "src.tennis_scene.visualization.blender.shots.ball_rays",
    "src.tennis_scene.visualization.blender.shots.camera_planes",
    "src.tennis_scene.visualization.blender.shots.ray_timeline",
    "src.tennis_scene.visualization.blender.shots.validate_rays",
    "src.tennis_scene.pipeline.components.blcs",
    # Model ownership and cleanup now belong to the inference runtime.
    "src.tennis_scene.pipeline.components.base",
    "src.tennis_scene.pipeline.components.plcs",
    "src.tennis_scene.pipeline.components.player_association",
    "src.tennis_scene.pipeline.dependency_graph",
    "src.tennis_scene.pipeline.observations",
    "src.tennis_scene.pipeline.utilts",
    "src.tennis_scene.pipeline.utilts.court_reference",
    # Modules relocated into runtime, provenance, and orchestration.
    "src.tennis_scene.pipeline.batching",
    "src.tennis_scene.pipeline.errors",
    "src.tennis_scene.pipeline.execution_plan",
    "src.tennis_scene.pipeline.inference_runtime",
    "src.tennis_scene.pipeline.model_assets",
    "src.tennis_scene.pipeline.model_resources",
    "src.tennis_scene.pipeline.runner",
    "src.tennis_scene.pipeline.tensorrt_assets",
    "src.tennis_scene.pipeline.appearance_media",
    "src.tennis_scene.pipeline.artifacts",
    "src.tennis_scene.pipeline.source_identity",
    "src.tennis_scene.pipeline.video_artifact",
    "src.tennis_scene.pipeline.body_artifacts",
    "src.tennis_scene.pipeline.clip_inputs",
    "src.tennis_scene.pipeline.dataset_publication",
    "src.tennis_scene.pipeline.ecpose_artifacts",
    "src.tennis_scene.pipeline.feature_flags",
    "src.tennis_scene.pipeline.orchestrator",
    "src.tennis_scene.pipeline.people_artifacts",
    "src.tennis_scene.pipeline.source",
    "src.tennis_scene.pipeline.video_batch",
    # Modules relocated into the court and ball components.
    "src.tennis_scene.pipeline.court_assets",
    "src.tennis_scene.pipeline.components.court_kp",
    "src.tennis_scene.pipeline.components.camera_geometry",
    "src.tennis_scene.pipeline.components.court_calibration",
    "src.tennis_scene.pipeline.components.court_side",
    "src.tennis_scene.pipeline.components.camera_alignment",
    "src.tennis_scene.pipeline.components.ball_detection",
    "src.tennis_scene.pipeline.components.ball_evidence",
    "src.tennis_scene.pipeline.components.ball_annotations",
    "src.tennis_scene.pipeline.components.ball_points",
    "src.tennis_scene.pipeline.components.ball_reconstruction",
    "src.tennis_scene.pipeline.components.annotation_triangulation",
    "src.tennis_scene.pipeline.imports.ball_annotations",
    # Retired ball candidate selectors and comparison rendering.
    "src.tennis_scene.pipeline.components.ball.selection.multiview",
    "src.tennis_scene.pipeline.components.ball.selection.tracklet_dp",
    "src.tennis_scene.visualization.ball3d",
    "src.tennis_scene.visualization.ball3d.rendering",
    "src.tennis_scene.visualization.ball3d.report",
    "src.tennis_scene.visualization.ball3d.tables",
    # Modules relocated into the people components.
    "src.tennis_scene.pipeline.components.person_detection",
    "src.tennis_scene.pipeline.components.person_features",
    "src.tennis_scene.pipeline.components.tracking_identity",
    "src.tennis_scene.pipeline.components.person_tracking",
    "src.tennis_scene.pipeline.components.player_selection",
    "src.tennis_scene.pipeline.components.pose_estimation",
    "src.tennis_scene.pipeline.components.association_appearance",
    "src.tennis_scene.pipeline.components.identity",
    "src.tennis_scene.pipeline.components.triangulation",
    # Modules relocated into the body, events, and scene components.
    "src.tennis_scene.pipeline.body_types",
    "src.tennis_scene.pipeline.components.body_view_selection",
    "src.tennis_scene.pipeline.components.hmr2_features",
    "src.tennis_scene.pipeline.components.gvhmr",
    "src.tennis_scene.pipeline.components.fasthmr",
    "src.tennis_scene.pipeline.components.ecpose",
    "src.tennis_scene.pipeline.components.player_reconstruction",
    "src.tennis_scene.pipeline.components.body_placement",
    "src.tennis_scene.pipeline.components.event_detection",
    "src.tennis_scene.pipeline.assembly",
    "src.tennis_scene.pipeline.components.scene_assembly",
    "src.tennis_scene.pipeline.components.monocular_plcs",
    "src.tennis_scene.pipeline.definition",
    *TENNIS_SCENE_MODULES_REPLACED_BY_PACKAGES,
    "src.tennis_scene.human_annotation.app",
    "src.tennis_scene.human_annotation.migration",
    "src.tennis_scene.human_annotation.render",
    "src.tennis_scene.dataset_pipeline",
    "src.tennis_scene.dataset_pipeline.assemble",
    "src.tennis_scene.dataset_pipeline.blcs_training",
    "src.tennis_scene.dataset_pipeline.build",
    "src.tennis_scene.dataset_pipeline.checkpoint_integrity",
    "src.tennis_scene.dataset_pipeline.checkpoint_warning",
    "src.tennis_scene.dataset_pipeline.configuration",
    "src.tennis_scene.dataset_pipeline.court",
    "src.tennis_scene.dataset_pipeline.detector_ball",
    "src.tennis_scene.dataset_pipeline.features",
    "src.tennis_scene.dataset_pipeline.geometry",
    "src.tennis_scene.dataset_pipeline.legacy",
    "src.tennis_scene.dataset_pipeline.orchestration",
    "src.tennis_scene.dataset_pipeline.people",
    "src.tennis_scene.dataset_pipeline.person_association",
    "src.tennis_scene.dataset_pipeline.preparation",
    "src.tennis_scene.dataset_pipeline.provenance",
    "src.tennis_scene.dataset_pipeline.quality",
    "src.tennis_scene.dataset_pipeline.quality_report",
    "src.tennis_scene.dataset_pipeline.refinement",
    "src.tennis_scene.dataset_pipeline.reprojection_audit",
    "src.tennis_scene.dataset_pipeline.review",
    "src.tennis_scene.dataset_pipeline.teacher_review",
    "src.tennis_scene.reference_pipeline",
    "src.tennis_scene.reference_pipeline.observations",
    "src.tennis_scene.reference_pipeline.reconstruction",
    "src.tennis_scene.reference_pipeline.reference",
    "src.tennis_scene.reference_pipeline.rendering",
    "src.tennis_scene.scripts.assemble_slcs_dataset",
    "src.tennis_scene.scripts.build_real_rgb",
    "src.tennis_scene.scripts.build_slcs_dataset",
    "src.tennis_scene.scripts.export_clips",
    "src.tennis_scene.scripts.import_broadcast_ball",
    "src.tennis_scene.scripts.migrate_video_clip_layout",
    "src.tennis_scene.scripts.prepare_blcs_real_dataset",
    "src.tennis_scene.scripts.reconstruct_reference_clip",
    "src.tennis_scene.scripts.render_reconstruction_review",
    "src.tennis_scene.scripts.report_slcs_dataset_quality",
    # Visualization modules moved together; some were added after BASE_REVISION.
    "src.tennis_scene.rendering",
    "src.tennis_scene.rendering.smpl_court",
    "src.tennis_scene.rendering.tennis_scene_renderer",
    "src.tennis_scene.review",
    "src.tennis_scene.review.snapshot",
    "src.tennis_scene.review.trajectory",
    "src.tennis_scene.review.web",
)
ISSUE_695_REMOVAL_PREFIXES = ("src.synthetic_data_generation.",)
SUPPORTED_TASK_LOCAL_MODULES = frozenset(
    {
        "src.tasks.base.data.chunk_manager",
        "src.tasks.base.data.chunked_datamodule",
        "src.tasks.base.data.dataset_writer",
        "src.tasks.base.data.scene_dataset",
        "src.tasks.base.training.chunk_rotation_callback",
        "src.tasks.blcs.data.chunk_manager",
        "src.tasks.blcs.generate_dataset.io.dataset_io",
        "src.tasks.blcs.scripts.generate_dataset",
        "src.tasks.blcs.scripts.preview_augmentation",
        "src.tasks.blcs.scripts.visualize",
        "src.tasks.blcs.visualization.orchestrator",
        "src.tasks.plcs.data.chunk_manager",
        "src.tasks.plcs.generate_dataset.io.dataset_io",
        "src.tasks.plcs.scripts.generate_dataset",
        "src.tasks.plcs.scripts.preview_augmentation",
        "src.tasks.plcs.scripts.visualize",
        "src.tasks.plcs.visualization.orchestrator",
        "src.utils.data.scene_io",
    }
)
COURT_LINE_PREPROCESSING_CONSUMERS = {
    "src/tasks/court_detection/inference/predictor.py": (
        "self.adapter.spec.short_side",
        "self.model.short_side",
    ),
}
EXPECTED_DIRECT_FORWARD_VALIDATION_BOUNDARIES = {
    # The compiler-disabled native CUDA boundary validates dtype/device,
    # spatial metadata and im2col divisibility before unsafe native dispatch.
    # Construction/loading on CPU stays portable; actual execution has no
    # CPU/reference fallback. Covered by explicit CPU rejection and L4 tests.
    ("src.utils.models.components.ops.msda.api.OfficialMSDeformAttn.forward", "Python raise"): 9,
    ("src.utils.models.components.ops.msda.api.OfficialMSDeformAttn.forward", "Python shape/value validation branch"): 6,
    # The standalone loss accepts a prediction with optional heads. Reject an
    # active term with a missing head rather than silently contributing zero.
    # These two structural checks do not inspect tensor values or alter state.
    ("src.tasks.blcs.training.losses.BLCSLoss.forward", "Python raise"): 2,
    # Native RGB preprocessing guards only static dtype/shape metadata. These
    # deliberately reject ambiguous inputs; fullgraph capture is covered by
    # tests/unit/tasks/ball_detection/preprocessing/test_mdd.py and the real
    # CUDA/Inductor numerical diagnostic.
    (
        "src.tasks.ball_detection.preprocessing.mdd.RGBToMDD.forward",
        "Python raise",
    ): 1,
    (
        "src.tasks.ball_detection.preprocessing.mdd.RGBToMDD.forward",
        "Python shape/value validation branch",
    ): 1,
    (
        "src.tasks.ball_detection.preprocessing.mdd.RGBToMDD.luminance_to_mdd",
        "Python raise",
    ): 1,
    (
        "src.tasks.ball_detection.preprocessing.mdd.RGBToMDD.luminance_to_mdd",
        "Python shape/value validation branch",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel.forward",
        "Python assert",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel._decode_with_transformer",
        "Python raise",
    ): 2,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel._feature_forward_values",
        "Python raise",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtPose10DHead.forward",
        "Python raise",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtPose10DHead.forward",
        "Python shape/value validation branch",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder._validate_input",
        "Python raise",
    ): 6,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder._validate_input",
        "Python shape/value validation branch",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder._validate_patch_valid_mask",
        "Python raise",
    ): 4,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder._validate_patch_valid_mask",
        "Python shape/value validation branch",
    ): 2,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.build_patch_positions",
        "Python raise",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.build_patch_positions",
        "Python shape/value validation branch",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.build_patch_positions",
        "runtime implementation/type selection via type",
    ): 2,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.forward",
        "forward validation helper self._validate_input",
    ): 1,
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.forward",
        "forward validation helper self._validate_patch_valid_mask",
    ): 1,
    (
        "src.utils.models.architectures.transformer_sequence_discriminator.TransformerSequenceDiscriminator.forward",
        "Python raise",
    ): 9,
    (
        "src.utils.models.architectures.transformer_sequence_discriminator.TransformerSequenceDiscriminator.forward",
        "Python shape/value validation branch",
    ): 5,
    (
        "src.utils.models.architectures.transformer_sequence_discriminator.TransformerSequenceDiscriminator.forward",
        "runtime implementation/type selection via isinstance",
    ): 2,
}
BLCS_SINGLE_VIEW_MASK_PATH = (
    "src.tasks.blcs.models.blcs_model.BLCSModel.forward",
    "src.tasks.blcs.models.components.padding.build_single_view_padding_masks",
)
BLCS_SINGLE_VIEW_COURT_COUNT_VALIDATION_PATH = (
    *BLCS_SINGLE_VIEW_MASK_PATH,
    "src.tasks.blcs.models.components.padding._validate_num_court_tokens",
)
BLCS_SINGLE_VIEW_PADDING_VALIDATION_PATH = (
    *BLCS_SINGLE_VIEW_MASK_PATH,
    "src.tasks.blcs.models.components.padding._validate_padding_mask",
)
BLCS_SINGLE_VIEW_OUTPUT_MASK_PATH = (
    "src.tasks.blcs.models.blcs_model.BLCSModel.forward",
    "src.tasks.blcs.models.components.padding.mask_trajectory_outputs",
)
BLCS_AXIAL_MASK_PATH = (
    "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel.forward",
    "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel._encode_views",
    "src.tasks.blcs.models.components.padding.build_axial_padding_masks",
)
BLCS_AXIAL_PADDING_VALIDATION_PATH = (
    *BLCS_AXIAL_MASK_PATH,
    "src.tasks.blcs.models.components.padding._validate_padding_mask",
)
BLCS_AXIAL_OUTPUT_MASK_PATH = (
    "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel.forward",
    "src.tasks.blcs.models.components.padding.mask_trajectory_outputs",
)
BLCS_AXIAL_REFERENCE_OUTPUT_MASK_PATH = (
    "src.tasks.blcs.models.blcs_multiview_axial_reference_model."
    "BLCSMultiViewAxialReferenceModel.forward",
    "src.tasks.blcs.models.components.padding.mask_trajectory_outputs",
)
BLCS_FIXED_QUERY_MASK_PATH = (
    "src.tasks.blcs.models.blcs_track_query_model.BLCSTrackQueryModel.forward",
    "src.tasks.blcs.models.blcs_track_query_model."
    "BLCSTrackQueryModel._forward_with_spatial_coordinates",
    "src.utils.models.multiview_padding.build_fixed_query_padding_masks",
)
BLCS_SPATIAL_COORDINATE_VALIDATION_PATH = (
    "src.tasks.blcs.models.blcs_track_query_model.BLCSTrackQueryModel.forward",
    "src.tasks.blcs.models.blcs_track_query_model."
    "BLCSTrackQueryModel.build_spatial_coordinates",
)
BLCS_COMPRESSED_SPATIAL_MASK_PATH = (
    "src.tasks.blcs.models.blcs_track_query_model.BLCSTrackQueryModel.forward",
    "src.tasks.blcs.models.blcs_track_query_model."
    "BLCSTrackQueryModel._forward_with_spatial_coordinates",
    "src.utils.models.multiview_padding.build_compressed_spatial_attention_keep_mask",
)
PLCS_SPATIAL_COORDINATE_VALIDATION_PATH = (
    "src.tasks.plcs.models.plcs_track_query_model.PLCSTrackQueryModel.forward",
    "src.tasks.plcs.models.plcs_track_query_model."
    "PLCSTrackQueryModel.build_spatial_coordinates",
)
PLCS_FIXED_QUERY_MASK_PATH = (
    "src.tasks.plcs.models.plcs_track_query_model.PLCSTrackQueryModel.forward",
    "src.tasks.plcs.models.plcs_track_query_model."
    "PLCSTrackQueryModel._forward_with_spatial_coordinates",
    "src.utils.models.multiview_padding.build_fixed_query_padding_masks",
)
PLCS_COMPRESSED_SPATIAL_MASK_PATH = (
    "src.tasks.plcs.models.plcs_track_query_model.PLCSTrackQueryModel.forward",
    "src.tasks.plcs.models.plcs_track_query_model."
    "PLCSTrackQueryModel._forward_with_spatial_coordinates",
    "src.utils.models.multiview_padding.build_compressed_spatial_attention_keep_mask",
)
REFERENCE_COMPRESSED_COORDINATE_BUILDER_SUFFIX = (
    "src.tasks.base.models.track_query_reference."
    "build_compressed_track_query_spatial_coordinates",
    "src.tasks.base.models.track_query_reference._build_track_query_spatial_coordinates",
)
REFERENCE_INDEX_VALIDATION = (
    "src.tasks.base.data.track_query_reference.validate_reference_view_index"
)
REFERENCE_POSITIVE_INT_VALIDATION = (
    "src.tasks.base.models.track_query_reference._require_positive_int"
)
REFERENCE_CONTEXT_VALIDATION = (
    "src.tasks.base.models.track_query_reference.validate_reference_context_mask"
)
BLCS_REFERENCE_FORWARD = (
    "src.tasks.blcs.models.blcs_track_query_reference_model."
    "BLCSTrackQueryReferenceModel.forward"
)
BLCS_REFERENCE_SPATIAL_PATH = (
    BLCS_REFERENCE_FORWARD,
    "src.tasks.blcs.models.blcs_track_query_reference_model."
    "BLCSTrackQueryReferenceModel.build_spatial_coordinates",
)
BLCS_REFERENCE_BUILDER_PATH = (
    *BLCS_REFERENCE_SPATIAL_PATH,
    *REFERENCE_COMPRESSED_COORDINATE_BUILDER_SUFFIX,
)
PLCS_REFERENCE_FORWARD = (
    "src.tasks.plcs.models.plcs_track_query_reference_model."
    "PLCSTrackQueryReferenceModel.forward"
)
PLCS_REFERENCE_CONTEXT_PATH = (
    PLCS_REFERENCE_FORWARD,
    REFERENCE_CONTEXT_VALIDATION,
)
PLCS_REFERENCE_SPATIAL_PATH = (
    PLCS_REFERENCE_FORWARD,
    "src.tasks.plcs.models.plcs_track_query_reference_model."
    "PLCSTrackQueryReferenceModel.build_spatial_coordinates",
)
PLCS_REFERENCE_BUILDER_PATH = (
    *PLCS_REFERENCE_SPATIAL_PATH,
    *REFERENCE_COMPRESSED_COORDINATE_BUILDER_SUFFIX,
)
TRANSFORMER_SEQUENCE_DISCRIMINATOR_PATH = (
    "src.utils.models.architectures.transformer_sequence_discriminator."
    "TransformerSequenceDiscriminator.forward",
)
COURT_POSE_HEAD_PATH = (
    "src.tasks.court_detection.models.dinov3_dpt.CourtPose10DHead.forward",
)
COURT_HIERARCHICAL_PATH = (
    "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel.forward",
)
COURT_TRANSFORMER_PATH = (
    "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.forward",
)
COURT_TRANSFORMER_INPUT_VALIDATION_PATH = (
    *COURT_TRANSFORMER_PATH,
    "src.tasks.court_detection.models.dinov3_dpt."
    "CourtTransformerEncoder._validate_input",
)
COURT_TRANSFORMER_PATCH_VALIDATION_PATH = (
    *COURT_TRANSFORMER_PATH,
    "src.tasks.court_detection.models.dinov3_dpt."
    "CourtTransformerEncoder._validate_patch_valid_mask",
)
COURT_TRANSFORMER_PATCH_POSITIONS_PATH = (
    *COURT_TRANSFORMER_PATH,
    "src.tasks.court_detection.models.dinov3_dpt.build_patch_positions",
)
EXPECTED_TRANSITIVE_FORWARD_VALIDATION_BOUNDARIES_BY_PATH = {
    ("src.utils.models.components.ops.msda.api.OfficialMSDeformAttn.forward",): {
        "Python raise": 9, "Python shape/value validation branch": 6,
    },
    # Shared physical integration/normalization retain their public contracts.
    # Keep these exact paths/counts; do not hide other checks in BLCS forward.
    ("src.tasks.blcs.training.losses.BLCSLoss.forward",): {"Python raise": 2},
    (
        "src.tasks.blcs.training.losses.BLCSLoss.forward",
        "src.tasks.blcs.physics.rollout.rollout_residuals",
    ): {"Python shape/value validation branch": 1},  # skip empty support
    (
        "src.tasks.blcs.training.losses.BLCSLoss.forward",
        "src.tasks.blcs.physics.rollout.rollout_residuals",
        "src.utils.physics.ball.integrate.integrate_flight",
    ): {"Python raise": 1},
    (
        "src.tasks.blcs.training.losses.BLCSLoss.forward",
        "src.utils.schema.court_normalization.denormalize_court_position",
        "src.utils.schema.court_normalization._denormalize",
    ): {
        "Python shape/value validation branch": 1,
        "forward validation helper _validate_coordinates": 1,
        "runtime implementation/type selection via isinstance": 1,
    },
    (
        "src.tasks.blcs.training.losses.BLCSLoss.forward",
        "src.utils.schema.court_normalization.denormalize_court_position",
        "src.utils.schema.court_normalization._denormalize",
        "src.utils.schema.court_normalization._validate_coordinates",
    ): {
        "Python raise": 3,
        "Python shape/value validation branch": 2,
        "runtime implementation/type selection via isinstance": 1,
    },
    (
        "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel.forward",
        "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel._encode_views",
        "src.tasks.blcs.models.components.padding.build_axial_padding_masks",
    ): {
        "Python raise": 2,
        "Python shape/value validation branch": 1,
        "forward validation helper _validate_padding_mask": 1,
        "runtime implementation/type selection via type": 1,
    },
    (
        "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel.forward",
        "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel._encode_views",
        "src.tasks.blcs.models.components.padding.build_axial_padding_masks",
        "src.tasks.blcs.models.components.padding._validate_padding_mask",
    ): {
        "Python raise": 4,
        "Python shape/value validation branch": 3,
        "runtime implementation/type selection via isinstance": 1,
    },
    (
        "src.tasks.blcs.models.blcs_multiview_axial_model.BLCSMultiViewAxialModel.forward",
        "src.tasks.blcs.models.components.padding.mask_trajectory_outputs",
    ): {"Python raise": 1, "Python shape/value validation branch": 1},
    (
        "src.utils.models.architectures.transformer_sequence_discriminator.TransformerSequenceDiscriminator.forward",
    ): {
        "Python raise": 9,
        "Python shape/value validation branch": 5,
        "runtime implementation/type selection via isinstance": 2,
    },
    ("src.tasks.court_detection.models.dinov3_dpt.CourtPose10DHead.forward",): {
        "Python raise": 1,
        "Python shape/value validation branch": 1,
    },
    ("src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel.forward",): {
        "Python assert": 1
    },
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel.forward",
        "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel._decode_with_transformer",
    ): {"Python raise": 2},
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel.forward",
        "src.tasks.court_detection.models.dinov3_dpt.CourtHierarchicalModel._feature_forward_values",
    ): {"Python raise": 1},
    ("src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.forward",): {
        "forward validation helper self._validate_input": 1,
        "forward validation helper self._validate_patch_valid_mask": 1,
    },
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.forward",
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder._validate_input",
    ): {"Python raise": 6, "Python shape/value validation branch": 1},
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.forward",
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder._validate_patch_valid_mask",
    ): {"Python raise": 4, "Python shape/value validation branch": 2},
    (
        "src.tasks.court_detection.models.dinov3_dpt.CourtTransformerEncoder.forward",
        "src.tasks.court_detection.models.dinov3_dpt.build_patch_positions",
    ): {
        "Python raise": 1,
        "Python shape/value validation branch": 1,
        "runtime implementation/type selection via type": 2,
    },
}
EXPECTED_TRANSITIVE_FORWARD_VALIDATION_BOUNDARIES = {
    (call_path, violation): count
    for call_path, expected in (
        EXPECTED_TRANSITIVE_FORWARD_VALIDATION_BOUNDARIES_BY_PATH.items()
    )
    for violation, count in expected.items()
}
COMPATIBILITY_RETENTION_PATTERN = re.compile(
    r"\b(?:retain(?:ed|ing)?|ke(?:ep|pt)|preserv(?:e|ed|ing))\b"
    r"[^.!?\n]{0,100}\bfor compatibility\b",
    flags=re.IGNORECASE,
)
COURT_VIEW_SYMBOL_AUTHORITIES = {
    "COURT_KP20_HALF_TURN_INDEX": "src/utils/schema/court.py",
    **{
        symbol: "src/tasks/base/generate_dataset/court_view.py"
        for symbol in (
            "RZ_PI_ROTATION_3D",
            "camera_extrinsics_physical_to_target",
            "camera_extrinsics_target_to_physical",
            "classify_camera_court_side",
            "court_headings_physical_to_target",
            "court_headings_target_to_physical",
            "court_points_physical_to_target",
            "court_points_target_to_physical",
            "court_vectors_physical_to_target",
            "court_vectors_target_to_physical",
            "court_world_joints_physical_to_target",
            "court_world_joints_target_to_physical",
            "validate_court_keypoint_mapping",
        )
    },
}


def _git_paths(*arguments: str) -> tuple[str, ...]:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return tuple(path for path in completed.stdout.splitlines() if path)


def _file_version(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _tree_fingerprints(trees: Mapping[Path, ast.Module]) -> dict[Path, bytes]:
    return {
        path: hashlib.sha256(ast.dump(tree, include_attributes=True).encode()).digest()
        for path, tree in trees.items()
    }


@dataclass(frozen=True)
class _RepositorySnapshot:
    python_files: tuple[Path, ...]
    consumer_files: tuple[Path, ...]
    reference_python_files: tuple[Path, ...]
    texts: Mapping[Path, str]
    trees: Mapping[Path, ast.Module]
    file_versions: Mapping[Path, tuple[int, int, int, int, int]]
    tree_fingerprints: Mapping[Path, bytes]

    def assert_unchanged(self) -> None:
        changed_files = [
            str(path)
            for path, version in self.file_versions.items()
            if _file_version(path) != version
        ]
        assert not changed_files, f"repository snapshot source changed: {changed_files}"
        fingerprints = _tree_fingerprints(self.trees)
        changed_trees = [
            str(path)
            for path, fingerprint in self.tree_fingerprints.items()
            if fingerprints[path] != fingerprint
        ]
        assert not changed_trees, f"shared repository AST mutated: {changed_trees}"


def _scan_repository() -> _RepositorySnapshot:
    # One inventory, one read per input, and one parse per Python file. The
    # snapshot belongs to this module invocation, never to a process-wide cache.
    paths = tuple(
        dict.fromkeys(
            REPOSITORY_ROOT / relative
            for relative in _git_paths(
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "src",
                "scripts",
                ".spin",
                "experiments",
                "tests",
            )
            if not relative.startswith((
                "src/submodules/vendor/",
                "src/utils/models/components/ops/msda/vendor/",
            ))
            and (REPOSITORY_ROOT / relative).is_file()
        )
    )
    reference_python_files = tuple(path for path in paths if path.suffix == ".py")
    python_files = tuple(
        path
        for path in reference_python_files
        if path.is_relative_to(REPOSITORY_ROOT / "src")
        and path.parent != REPOSITORY_ROOT / "src"  # Preserve src/**/*.py scope.
    )
    suffixes = {".json", ".py", ".pyi", ".sh", ".toml", ".yaml", ".yml"}
    consumer_files = tuple(
        path
        for path in paths
        if path.suffix in suffixes
        and (
            not path.is_relative_to(REPOSITORY_ROOT / "tests")
            or path.is_relative_to(REPOSITORY_ROOT / "tests/benchmarks")
        )
    )
    inputs = tuple(dict.fromkeys((*reference_python_files, *consumer_files)))
    versions = {path: _file_version(path) for path in inputs}
    texts = {
        path: path.read_text(
            encoding="utf-8", errors="strict" if path.suffix == ".py" else "replace"
        )
        for path in inputs
    }
    trees = {
        path: ast.parse(texts[path], filename=str(path))
        for path in reference_python_files
    }
    snapshot = _RepositorySnapshot(
        python_files,
        consumer_files,
        reference_python_files,
        MappingProxyType(texts),
        MappingProxyType(trees),
        MappingProxyType(versions),
        MappingProxyType(_tree_fingerprints(trees)),
    )
    return snapshot


@pytest.fixture(scope="module")
def repository_snapshot() -> Iterator[_RepositorySnapshot]:
    snapshot = _scan_repository()
    yield snapshot
    # AST nodes are mutable Python objects even behind MappingProxyType. Guard
    # every real consumer, including visitors added later, against state leakage.
    snapshot.assert_unchanged()


ForwardFunction = tuple[Path, ast.FunctionDef | ast.AsyncFunctionDef, tuple[str, ...]]


@pytest.fixture(scope="module")
def transitive_forward_inventory(
    repository_snapshot: _RepositorySnapshot,
) -> tuple[ForwardFunction, ...]:
    return tuple(_transitive_forward_functions(repository_snapshot))


def _module_name_from_source_path(path: str) -> str:
    source = Path(path).with_suffix("")
    parts = source.parts[:-1] if source.name == "__init__" else source.parts
    return ".".join(parts)


def _source_module_name(path: Path) -> str:
    return _module_name_from_source_path(str(path.relative_to(REPOSITORY_ROOT)))


def _deleted_repository_modules() -> frozenset[str]:
    paths = _git_paths(
        "diff",
        "--no-renames",
        "--diff-filter=D",
        "--name-only",
        BASE_REVISION,
        "--",
        "src",
    )
    modules = frozenset(
        _module_name_from_source_path(path) for path in paths if path.endswith(".py")
    )
    return frozenset(module for module in modules if _module_path(module) is None)


def _source_reference(path: Path, node: ast.AST) -> str:
    return f"{path.relative_to(REPOSITORY_ROOT)}:{getattr(node, 'lineno', 0)}"


def _qualified_name(node: ast.expr | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _qualified_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _call_name(node: ast.Call) -> str:
    return _qualified_name(node.func)


def _declaration_retains_compatibility(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    docstring = ast.get_docstring(node, clean=False)
    return (
        docstring is not None
        and COMPATIBILITY_RETENTION_PATTERN.search(docstring) is not None
    )


def _function_parameters(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> frozenset[str]:
    arguments = node.args
    names = {
        argument.arg
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        )
    }
    if arguments.vararg is not None:
        names.add(arguments.vararg.arg)
    if arguments.kwarg is not None:
        names.add(arguments.kwarg.arg)
    return frozenset(names)


def _is_passthrough_argument(node: ast.expr, parameters: frozenset[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in parameters
    if isinstance(node, ast.Constant):
        return True
    return isinstance(node, ast.Starred) and _is_passthrough_argument(
        node.value,
        parameters,
    )


def _is_delegating_call(
    node: ast.expr,
    *,
    member_name: str,
    parameters: frozenset[str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    target = _qualified_name(node.func)
    if not target or target.rsplit(".", maxsplit=1)[-1] == member_name:
        return False
    return all(
        _is_passthrough_argument(argument, parameters) for argument in node.args
    ) and all(
        _is_passthrough_argument(keyword.value, parameters) for keyword in node.keywords
    )


def _attribute_root(node: ast.Attribute) -> ast.expr:
    value: ast.expr = node
    while isinstance(value, ast.Attribute):
        value = value.value
    return value


def _is_direct_forward_value(
    node: ast.expr,
    *,
    member_name: str,
    parameters: frozenset[str],
) -> bool:
    if _is_delegating_call(
        node,
        member_name=member_name,
        parameters=parameters,
    ):
        return True
    if isinstance(node, ast.Name):
        return node.id in parameters
    if isinstance(node, ast.Attribute):
        root = _attribute_root(node)
        return isinstance(root, ast.Name) and root.id in {"self", "cls"}
    return False


def _assigned_names(node: ast.expr) -> frozenset[str]:
    if isinstance(node, ast.Name):
        return frozenset({node.id})
    if isinstance(node, (ast.Tuple, ast.List)):
        return frozenset(
            name for element in node.elts for name in _assigned_names(element)
        )
    return frozenset()


def _is_binding_projection(node: ast.expr, bindings: frozenset[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in bindings
    if isinstance(node, ast.Attribute):
        return _is_binding_projection(node.value, bindings)
    if isinstance(node, ast.Subscript):
        return _is_binding_projection(node.value, bindings)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_binding_projection(element, bindings) for element in node.elts)
    return False


def _is_private_non_dunder(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _is_pure_forwarding_member(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    if not _is_private_non_dunder(node.name):
        return False
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    parameters = _function_parameters(node)
    if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value:
        return _is_direct_forward_value(
            body[0].value,
            member_name=node.name,
            parameters=parameters,
        )
    if len(body) != 2 or not isinstance(body[1], ast.Return) or body[1].value is None:
        return False
    assignment = body[0]
    if isinstance(assignment, ast.Assign) and len(assignment.targets) == 1:
        target = assignment.targets[0]
        value = assignment.value
    elif isinstance(assignment, ast.AnnAssign) and assignment.value is not None:
        target = assignment.target
        value = assignment.value
    else:
        return False
    bindings = _assigned_names(target)
    return (
        bool(bindings)
        and _is_delegating_call(
            value,
            member_name=node.name,
            parameters=parameters,
        )
        and _is_binding_projection(body[1].value, bindings)
    )


def _referenced_member_names(trees: Iterable[ast.Module]) -> frozenset[str]:
    references: set[str] = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                references.add(node.attr)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                references.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                references.add(node.value)
    return frozenset(references)


def _unused_private_forwarders(
    tree: ast.Module,
    referenced_names: frozenset[str],
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
    return tuple(
        member
        for class_node in ast.walk(tree)
        if isinstance(class_node, ast.ClassDef)
        for member in class_node.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
        and member.name not in referenced_names
        and _is_pure_forwarding_member(member)
    )


def _is_main_guard(node: ast.If) -> bool:
    return (
        isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Eq)
        and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value == "__main__"
    )


def _module_path(module: str, *, include_package: bool = True) -> Path | None:
    relative = Path(*module.split("."))
    module_file = REPOSITORY_ROOT / relative.with_suffix(".py")
    if module_file.is_file():
        return module_file
    package_file = REPOSITORY_ROOT / relative / "__init__.py"
    if include_package and package_file.is_file():
        return package_file
    return None


def _changed_or_untracked_paths(scope: str) -> set[str]:
    changed = set(_git_paths("diff", "--name-only", BASE_REVISION, "--", scope))
    changed.update(
        _git_paths("ls-files", "--others", "--exclude-standard", "--", scope)
    )
    return changed


def test_branch_contains_configuration_contract_merge() -> None:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", CONFIG_MERGE_REVISION, "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
    )
    assert completed.returncode == 0


def test_third_party_scope_contains_only_the_public_nht_gitlink() -> None:
    assert _changed_or_untracked_paths("third_party") == {"third_party/nht"}
    mode = _git_paths("ls-files", "-s", "--", "third_party/nht")
    assert len(mode) == 1 and mode[0].startswith("160000 ")


def test_court_line_preprocessing_size_has_one_public_surface(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    predictor_path = (
        REPOSITORY_ROOT / "src/tasks/court_detection/inference/predictor.py"
    )
    predictor_tree = repository_snapshot.trees[predictor_path]
    predictor_class = next(
        node
        for node in predictor_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "CourtLinePredictor"
    )
    assert not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "short_side"
        for node in predictor_class.body
    ), "CourtLinePredictor.short_side must not be restored as a compatibility shim"

    for relative, (
        canonical_surface,
        stale_surface,
    ) in COURT_LINE_PREPROCESSING_CONSUMERS.items():
        path = REPOSITORY_ROOT / relative
        tree = repository_snapshot.trees[path]
        attribute_names = {
            _qualified_name(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        assert canonical_surface in attribute_names, (
            f"{relative} must consume CourtModelSpec.short_side through the "
            "selected bundle-aware CourtModelIOAdapter"
        )
        assert stale_surface not in attribute_names, (
            f"{relative} still consumes the removed CourtLinePredictor.short_side"
        )


def test_library_main_guards_are_absent(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    violations: list[str] = []
    for path in repository_snapshot.python_files:
        tree = repository_snapshot.trees[path]
        relative = path.relative_to(REPOSITORY_ROOT)
        # Shot scripts are entrypoints for Blender's bundled Python, not repo libraries.
        allowed = (
            "scripts" in relative.parts
            or path.name == "__main__.py"
            or relative.is_relative_to("src/tennis_scene/visualization/blender/shots")
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _is_main_guard(node) and not allowed:
                violations.append(_source_reference(path, node))
    assert not violations, "library main guards:\n" + "\n".join(violations)


def _reachable_forward_functions(
    tree: ast.Module,
) -> Iterable[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]]:
    module_functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for class_node in (node for node in tree.body if isinstance(node, ast.ClassDef)):
        methods = {
            node.name: node
            for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        forward = methods.get("forward")
        if forward is None:
            continue
        pending = deque([forward])
        visited: set[str] = set()
        while pending:
            function = pending.popleft()
            identity = f"{class_node.name}.{function.name}"
            if identity in visited:
                continue
            visited.add(identity)
            yield function, identity
            for child in ast.walk(function):
                if not isinstance(child, ast.Call):
                    continue
                call = _call_name(child)
                target: ast.FunctionDef | ast.AsyncFunctionDef | None = None
                if call.startswith("self."):
                    target = methods.get(call.removeprefix("self."))
                elif "." not in call:
                    target = module_functions.get(call)
                if target is not None:
                    pending.append(target)


def _absolute_import_module(
    *,
    current_module: str,
    current_path: Path,
    imported_module: str | None,
    level: int,
) -> str:
    if level == 0:
        return imported_module or ""
    current_parts = current_module.split(".")
    package_parts = (
        current_parts if current_path.name == "__init__.py" else current_parts[:-1]
    )
    keep = len(package_parts) - (level - 1)
    if keep < 0:
        return ""
    suffix = [] if imported_module is None else imported_module.split(".")
    return ".".join([*package_parts[:keep], *suffix])


SceneImport = tuple[ast.Import | ast.ImportFrom | ast.Call, tuple[str, ...]]


def _in_module(name: str, module: str) -> bool:
    return name == module or name.startswith(f"{module}.")


def _dynamic_import_names(nodes: Iterable[ast.AST]) -> dict[str, str]:
    calls = {
        "importlib.import_module": "import_module",
        "__import__": "__import__",
        "builtins.__import__": "__import__",
    }
    functions = {"importlib": "import_module", "builtins": "__import__"}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and (function := functions.get(alias.name)):
                    calls[f"{alias.asname}.{function}"] = function
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            function = functions.get(node.module)
            for alias in node.names:
                if function and alias.name == function:
                    calls[alias.asname or alias.name] = function
    return calls


def _import_argument(node: ast.Call, index: int, keyword: str) -> ast.expr | None:
    if index < len(node.args):
        return node.args[index]
    return next((arg.value for arg in node.keywords if arg.arg == keyword), None)


def _literal_import_package(anchor: ast.expr | None, package: str) -> str | None:
    if isinstance(anchor, ast.Constant) and isinstance(anchor.value, str):
        return anchor.value
    if isinstance(anchor, ast.Name) and anchor.id == "__package__":
        return package
    return None


def _dynamic_import_targets(
    node: ast.Call, function: str, package: str
) -> tuple[str, ...] | None:
    if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
        keyword.arg is None for keyword in node.keywords
    ):
        return None
    name = _import_argument(node, 0, "name")
    if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
        return None
    module: str = name.value
    members: list[str] = []
    if function == "import_module" and module.startswith("."):
        anchor = _literal_import_package(_import_argument(node, 1, "package"), package)
        if anchor is None:
            return None
        package = anchor
    elif function == "__import__":
        level = _import_argument(node, 4, "level")
        if level is not None:
            if not isinstance(level, ast.Constant) or type(level.value) is not int:
                return None
            if level.value:
                namespace = _import_argument(node, 1, "globals")
                if isinstance(namespace, ast.Dict):
                    package_expr = next((
                        value for key, value in zip(namespace.keys, namespace.values, strict=True)
                        if isinstance(key, ast.Constant) and key.value == "__package__"
                    ), None)
                    resolved_package = _literal_import_package(package_expr, package)
                    if resolved_package is None:
                        return None
                    package = resolved_package
                elif not (
                    isinstance(namespace, ast.Call) and _call_name(namespace) == "globals"
                    and not namespace.args and not namespace.keywords
                ):
                    return None
                module = "." * level.value + module
        fromlist = _import_argument(node, 3, "fromlist")
        if fromlist is not None:
            if not isinstance(fromlist, (ast.List, ast.Tuple)):
                return None
            for member in fromlist.elts:
                if not isinstance(member, ast.Constant) or not isinstance(member.value, str):
                    return None
                members.append(member.value)
    try:
        module = resolve_name(module, package)
    except ImportError:
        return None
    return (module, *(f"{module}.{member}" for member in members))


def _tennis_scene_imports(path: Path, tree: ast.Module) -> Iterator[SceneImport]:
    current_module = _source_module_name(path)
    package = current_module if path.name == "__init__.py" else current_module.rpartition(".")[0]
    nodes = list(ast.walk(tree))
    dynamic_imports = _dynamic_import_names(nodes)
    for node in nodes:
        if isinstance(node, ast.Import):
            names = tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = _absolute_import_module(
                current_module=current_module,
                current_path=path,
                imported_module=node.module,
                level=node.level,
            )
            # Include each named member so that `from .. import recipes` and
            # grouped imports cannot hide a dependency behind a parent package.
            names = (module, *(f"{module}.{alias.name}" for alias in node.names))
        elif isinstance(node, ast.Call) and (function := dynamic_imports.get(_call_name(node))):
            targets = _dynamic_import_targets(node, function, package)
            if targets is None:
                yield node, ()
                continue
            names = targets
        else:
            continue
        scene_names = tuple(
            name for name in names if _in_module(name, TENNIS_SCENE_MODULE)
        )
        if scene_names:
            yield node, scene_names


@pytest.fixture(scope="module")
def tennis_scene_imports(
    repository_snapshot: _RepositorySnapshot,
) -> Mapping[Path, tuple[SceneImport, ...]]:
    return {
        path: tuple(_tennis_scene_imports(path, repository_snapshot.trees[path]))
        for path in repository_snapshot.reference_python_files
    }


def _repository_function_index(
    repository_snapshot: _RepositorySnapshot,
) -> tuple[
    dict[
        tuple[str, str | None, str],
        tuple[Path, ast.FunctionDef | ast.AsyncFunctionDef],
    ],
    dict[str, dict[str, str]],
]:
    functions: dict[
        tuple[str, str | None, str],
        tuple[Path, ast.FunctionDef | ast.AsyncFunctionDef],
    ] = {}
    imports: dict[str, dict[str, str]] = {}
    for path in repository_snapshot.python_files:
        module = _source_module_name(path)
        tree = repository_snapshot.trees[path]
        module_imports: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions[(module, None, node.name)] = (path, node)
            elif isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        functions[(module, node.name, child.name)] = (path, child)
            elif isinstance(node, ast.ImportFrom):
                imported_module = _absolute_import_module(
                    current_module=module,
                    current_path=path,
                    imported_module=node.module,
                    level=node.level,
                )
                if imported_module.startswith("src"):
                    for alias in node.names:
                        if alias.name != "*":
                            module_imports[alias.asname or alias.name] = (
                                f"{imported_module}.{alias.name}"
                            )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("src") and alias.asname:
                        module_imports[alias.asname] = alias.name
        imports[module] = module_imports
    return functions, imports


def _repository_function_target(
    qualified_symbol: str,
    *,
    functions: dict[
        tuple[str, str | None, str],
        tuple[Path, ast.FunctionDef | ast.AsyncFunctionDef],
    ],
    imports: dict[str, dict[str, str]],
    seen: frozenset[str] = frozenset(),
) -> tuple[str, str | None, str] | None:
    if qualified_symbol in seen:
        return None
    parts = qualified_symbol.split(".")
    modules = set(imports)
    for split_at in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:split_at])
        remaining = parts[split_at:]
        if module not in modules or len(remaining) != 1:
            continue
        symbol = remaining[0]
        direct = (module, None, symbol)
        if direct in functions:
            return direct
        reexport = imports[module].get(symbol)
        if reexport is not None:
            return _repository_function_target(
                reexport,
                functions=functions,
                imports=imports,
                seen=seen | {qualified_symbol},
            )
        return None
    return None


def _transitive_forward_functions(
    repository_snapshot: _RepositorySnapshot,
) -> Iterable[ForwardFunction]:
    functions, imports = _repository_function_index(repository_snapshot)
    roots: list[tuple[str, str | None, str]] = []
    for identity, (path, _) in functions.items():
        module, class_name, function_name = identity
        relative = path.relative_to(REPOSITORY_ROOT).as_posix()
        module_owner = (
            relative.startswith("src/utils/models/")
            or relative.startswith("src/utils/losses/")
            or "/models/" in relative
            or "/training/" in relative
        )
        if class_name is not None and function_name == "forward" and module_owner:
            roots.append(identity)

    for root in roots:
        module, class_name, _ = root
        if class_name is None:
            continue
        pending: deque[tuple[tuple[str, str | None, str], tuple[str, ...]]] = deque(
            [(root, (f"{module}.{class_name}.forward",))]
        )
        visited: set[tuple[str, str | None, str]] = set()
        while pending:
            identity, call_path = pending.popleft()
            if identity in visited:
                continue
            visited.add(identity)
            path, function = functions[identity]
            yield path, function, call_path
            module, class_name, _ = identity
            module_imports = imports[module]
            for child in ast.walk(function):
                if not isinstance(child, ast.Call):
                    continue
                call = _call_name(child)
                target: tuple[str, str | None, str] | None = None
                if class_name is not None and call.startswith("self."):
                    method = call.removeprefix("self.")
                    if "." not in method:
                        candidate = (module, class_name, method)
                        target = candidate if candidate in functions else None
                elif "." not in call:
                    local = (module, None, call)
                    if local in functions:
                        target = local
                    elif call in module_imports:
                        target = _repository_function_target(
                            module_imports[call],
                            functions=functions,
                            imports=imports,
                        )
                else:
                    prefix, _, suffix = call.partition(".")
                    qualified = (
                        f"{module_imports[prefix]}.{suffix}"
                        if prefix in module_imports
                        else call
                    )
                    if qualified.startswith("src."):
                        target = _repository_function_target(
                            qualified,
                            functions=functions,
                            imports=imports,
                        )
                if target is not None:
                    target_name = ".".join(part for part in target if part is not None)
                    pending.append((target, (*call_path, target_name)))


def _condition_uses_python_validation(node: ast.expr) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and child.attr in {"ndim", "shape"}:
            return True
        if isinstance(child, ast.Call):
            call = _call_name(child)
            if call in {"bool", "float", "int", "isinstance", "len", "type"}:
                return True
            if call.endswith((".dim", ".item")):
                return True
    return False


def _forward_violation(node: ast.AST) -> str | None:
    if isinstance(node, ast.Assert):
        return "Python assert"
    if isinstance(node, ast.Raise):
        return "Python raise"
    if isinstance(
        node, (ast.If, ast.IfExp, ast.While)
    ) and _condition_uses_python_validation(node.test):
        return "Python shape/value validation branch"
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets: list[ast.expr] = (
            node.targets if isinstance(node, ast.Assign) else [node.target]
        )
        if any(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            for target in targets
        ):
            return "module-state mutation"
    if not isinstance(node, ast.Call):
        return None
    call = _call_name(node)
    leaf = call.rsplit(".", maxsplit=1)[-1]
    if call in {"callable", "getattr", "hasattr", "isinstance", "setattr", "type"}:
        return f"runtime implementation/type selection via {call}"
    if leaf.startswith(
        ("check_", "ensure_", "require_", "validate_")
    ) or leaf.startswith(("_check", "_ensure", "_require", "_validate")):
        return f"forward validation helper {call}"
    if call in {
        "open",
        "print",
        "subprocess.Popen",
        "subprocess.run",
        "torch.load",
        "torch.save",
    } or call.startswith(("logger.", "logging.", "requests.")):
        return f"forward side effect {call}"
    if call.startswith(("nn.", "torch.nn.")) and leaf[:1].isupper():
        return f"module construction {call}"
    return None


def _assert_exact_forward_validation_boundaries(
    actual: Counter[tuple[BoundaryIdentityT, str]],
    expected: Mapping[tuple[BoundaryIdentityT, str], int],
    *,
    heading: str,
) -> None:
    expected_counter = Counter(expected)
    unexpected = actual - expected_counter
    missing = expected_counter - actual
    details = [
        *(
            f"unexpected {identity}: {violation} ({count})"
            for (identity, violation), count in sorted(
                unexpected.items(), key=lambda item: repr(item[0])
            )
        ),
        *(
            f"missing {identity}: {violation} ({count})"
            for (identity, violation), count in sorted(
                missing.items(), key=lambda item: repr(item[0])
            )
        ),
    ]
    assert not details, f"{heading}:\n" + "\n".join(details)


def test_repository_owned_forwards_are_computation_only(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    violations: Counter[tuple[str, str]] = Counter()
    for path in repository_snapshot.python_files:
        tree = repository_snapshot.trees[path]
        for function, identity in _reachable_forward_functions(tree):
            for node in ast.walk(function):
                violation = _forward_violation(node)
                if violation is not None:
                    qualified_identity = f"{_source_module_name(path)}.{identity}"
                    violations[(qualified_identity, violation)] += 1
    _assert_exact_forward_validation_boundaries(
        violations,
        EXPECTED_DIRECT_FORWARD_VALIDATION_BOUNDARIES,
        heading="forward contract violations",
    )


def test_transitive_repository_forward_helpers_are_computation_only(
    transitive_forward_inventory: tuple[ForwardFunction, ...],
) -> None:
    violations: Counter[tuple[tuple[str, ...], str]] = Counter()
    for _path, function, call_path in transitive_forward_inventory:
        for node in ast.walk(function):
            violation = _forward_violation(node)
            if violation is not None:
                violations[(call_path, violation)] += 1
    _assert_exact_forward_validation_boundaries(
        violations,
        EXPECTED_TRANSITIVE_FORWARD_VALIDATION_BOUNDARIES,
        heading="transitive forward contract violations",
    )


def test_forward_validation_boundary_controls_freeze_paths_and_counts() -> None:
    reason = "Python raise"
    expected_path: tuple[str, ...] = (
        "src.example.Model.forward",
        "src.example.validate_input",
    )
    expected: dict[tuple[tuple[str, ...], str], int] = {(expected_path, reason): 1}
    mutations: tuple[Counter[tuple[tuple[str, ...], str]], ...] = (
        Counter(
            {
                (
                    ("src.other.Model.forward", "src.example.validate_input"),
                    reason,
                ): 1
            }
        ),
        Counter(
            {
                (
                    (
                        "src.example.Model.forward",
                        "src.example.bridge",
                        "src.example.validate_input",
                    ),
                    reason,
                ): 1
            }
        ),
        Counter({(expected_path, reason): 2}),
    )

    for mutation in mutations:
        try:
            _assert_exact_forward_validation_boundaries(
                mutation,
                expected,
                heading="mutation",
            )
        except AssertionError as error:
            assert "unexpected" in str(error)
        else:
            raise AssertionError("rerouted or recounted validation was accepted")


def test_transitive_forward_inventory_keeps_shared_helper_roots_distinct(
    transitive_forward_inventory: tuple[ForwardFunction, ...],
) -> None:
    shared = "src.utils.models.components.rope.apply_rotary_emb"
    roots = {
        path[0] for _, _, path in transitive_forward_inventory if path[-1] == shared
    }
    assert {
        "src.utils.models.components.attention.MultiHeadSelfAttention.forward",
        "src.utils.models.components.attention.GroupedQuerySelfAttention.forward",
    } <= roots


def test_transitive_forward_inventory_crosses_repository_modules(
    transitive_forward_inventory: tuple[ForwardFunction, ...],
) -> None:
    call_paths = {call_path for _, _, call_path in transitive_forward_inventory}
    expected_cross_module_paths = {
        (
            "src.tasks.ball_detection.models.conv_next_unet.StemLayer.forward",
            "src.utils.tensor_utils.flatten_time_to_batch",
        ),
        (
            "src.utils.models.components.attention.MultiHeadSelfAttention.forward",
            "src.utils.models.components.attention.MultiHeadSelfAttention._apply_rope",
            "src.utils.models.components.rope.apply_rotary_emb",
        ),
    }
    assert expected_cross_module_paths <= call_paths


def test_removed_modules_have_no_forwarding_path_or_owned_reference(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    deleted = _deleted_repository_modules()
    original = frozenset(REMOVED_MODULES)
    assert original <= deleted
    # Audit the retired package name and every module removed under it.
    renamed = "src.tennis_scene.clip_studio"
    removed = (
        renamed,
        f"src.tennis_scene.scripts.{renamed.rsplit('.', 1)[-1]}",
        *(module for module in deleted if module.startswith(f"{renamed}.")),
        *REMOVED_MODULES,
        *BALL_STORE_REMOVED_MODULES,
        *BALL_MDD_CONSOLIDATION_REMOVED_MODULES,
        *COURT_INFERENCE_REMOVED_MODULES,
        *COURT_SINGLE_MODEL_REMOVED_MODULES,
        *COURT_OFFLINE_TARGET_REMOVED_MODULES,
        *TENNIS_SCENE_REMOVED_MODULES,
        *SINGLE_OBJECT_REMOVED_MODULES,
        *PERSON_TRACKING_REMOVED_MODULES,
        *CLEANUP_4875_TRACKING_REMOVED_MODULES,
        *CLEANUP_4875_SLCS_REMOVED_MODULES,
        *CLEANUP_4875_REMOVED_MODULES,
        *CLEANUP_4875_CSWA_REMOVED_MODULES,
        *CLEANUP_4875_RECIPES_REMOVED_MODULES,
    )
    unexpected = {
        module
        for module in deleted - frozenset(removed)
        if not module.startswith(ISSUE_695_REMOVAL_PREFIXES)
    }
    assert not unexpected, f"deletions outside the canonical migration: {unexpected}"

    missing = [
        module
        for module in removed
        if _module_path(
            module, include_package=module not in TENNIS_SCENE_MODULES_REPLACED_BY_PACKAGES,
        ) is not None
    ]
    assert not missing, f"removed modules still exist: {missing}"

    # Compiling inside the file/module Cartesian product thrashes re's bounded
    # cache. Keep the same two spellings and token boundary, compiled once.
    reference_patterns = {}
    for module in removed:
        path_spelling = re.escape(module.replace(".", "/"))
        package_children = TENNIS_SCENE_MODULES_REPLACED_BY_PACKAGES.get(module)
        if package_children is not None:
            # The retired module and its file are gone; its named submodules
            # now supply the public symbols and dynamic targets.
            children = "|".join(map(re.escape, package_children))
            parent, _, leaf = module.rpartition(".")
            reference_patterns[module] = re.compile(
                rf"{re.escape(module)}(?![A-Za-z0-9_]|\.(?:{children})\b)"
                rf"|{path_spelling}\.py\b"
                rf"|\bfrom\s+{re.escape(parent)}\s+import\s+\(?\s*{leaf}\b"
            )
            continue
        reference_patterns[module] = re.compile(
            "|".join(
                re.escape(reference) + r"(?![A-Za-z0-9_])"
                for reference in (module, module.replace(".", "/"))
            )
        )
    stale: list[str] = []
    for path in repository_snapshot.consumer_files:
        if path.resolve() == Path(__file__).resolve():
            continue
        text = repository_snapshot.texts[path]
        for module, pattern in reference_patterns.items():
            if pattern.search(text):
                stale.append(f"{path.relative_to(REPOSITORY_ROOT)}: {module}")
    assert not stale, "stale removed-module references:\n" + "\n".join(stale)


def _is_removed_tennis_scene_import(name: str) -> bool:
    for module in TENNIS_SCENE_REMOVED_MODULES:
        if not _in_module(name, module):
            continue
        children = TENNIS_SCENE_MODULES_REPLACED_BY_PACKAGES.get(module, ())
        child = name.removeprefix(f"{module}.").partition(".")[0]
        return name == module or child not in children
    return False


def test_tennis_scene_removed_modules_have_no_imports(
    tennis_scene_imports: Mapping[Path, tuple[SceneImport, ...]],
) -> None:
    violations = [
        f"{_source_reference(path, node)}: {name}"
        for path, imports in tennis_scene_imports.items()
        for node, names in imports
        for name in names
        if _is_removed_tennis_scene_import(name)
    ]
    assert not violations, "removed tennis-scene imports:\n" + "\n".join(violations)


def test_tennis_scene_dynamic_import_targets_are_explicit(
    tennis_scene_imports: Mapping[Path, tuple[SceneImport, ...]],
) -> None:
    violations = []
    for path, imports in tennis_scene_imports.items():
        if not path.is_relative_to(TENNIS_SCENE_ROOT):
            continue
        for node, names in imports:
            if not isinstance(node, ast.Call) or names:
                continue
            invocation = ast.unparse(node)
            source = _source_module_name(path)
            if not TENNIS_SCENE_DYNAMIC_IMPORT_ALLOWLIST.get((source, invocation)):
                violations.append(f"{_source_reference(path, node)}: {invocation}")
    assert not violations, "unresolved tennis-scene dynamic imports:\n" + "\n".join(violations)


def _tennis_scene_reexports(path: Path, tree: ast.Module) -> dict[str, str]:
    """Map explicitly exported names and aliases of module-level imports to their owners."""
    module = _source_module_name(path)
    imports: dict[str, str] = {}
    exported: set[str] = set()
    renamed: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            owner = _absolute_import_module(
                current_module=module, current_path=path,
                imported_module=node.module, level=node.level,
            )
            for alias in node.names:
                name = alias.asname or alias.name
                imports[name] = f"{owner}.{alias.name}"
                if alias.asname == alias.name or name == "*":
                    exported.add(name)
                elif alias.asname and not name.startswith("_"):
                    renamed.add(name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.partition(".")[0]
                imports[name] = alias.name if alias.asname else name
                if alias.asname == alias.name:
                    exported.add(name)
                elif alias.asname and not name.startswith("_"):
                    renamed.add(name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                if target.id == "__all__":
                    assert isinstance(node.value, (ast.List, ast.Tuple)), (
                        f"{_source_reference(path, node)}: __all__ must list names statically"
                    )
                    for item in node.value.elts:
                        assert isinstance(item, ast.Constant) and isinstance(item.value, str), (
                            f"{_source_reference(path, node)}: __all__ must list names statically"
                        )
                        exported.add(item.value)
                else:
                    root, dot, member = _qualified_name(node.value).partition(".")
                    if root in imports:
                        imports[target.id] = imports[root] + dot + member
                        if not target.id.startswith("_"):
                            exported.add(target.id)
                    else:
                        imports.pop(target.id, None)
    if renamed:
        used = {
            node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        exported.update(renamed - used)
    return {f"{module}.{name}": imports[name] for name in sorted(exported & imports.keys())}


def _unexpected_tennis_scene_reexports(path: Path, tree: ast.Module) -> list[str]:
    return [
        f"{name}: use {owner} directly"
        for name, owner in _tennis_scene_reexports(path, tree).items()
        if TENNIS_SCENE_REEXPORT_ALLOWLIST.get(name) != owner
    ]


def test_tennis_scene_does_not_reexport_imported_symbols(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    violations = [
        issue
        for path, tree in repository_snapshot.trees.items()
        if path.is_relative_to(TENNIS_SCENE_ROOT)
        for issue in _unexpected_tennis_scene_reexports(path, tree)
    ]
    assert not violations, "unexpected tennis-scene re-exports:\n" + "\n".join(violations)


def test_tennis_scene_components_are_grouped_by_domain() -> None:
    components = TENNIS_SCENE_ROOT / "pipeline/components"
    assert sorted(path.name for path in components.glob("*.py")) == ["__init__.py"]


@pytest.mark.parametrize("directory", ["configuration", "pipeline/recipes"])
def test_tennis_scene_package_declares_no_exports(
    repository_snapshot: _RepositorySnapshot,
    directory: str,
) -> None:
    package = TENNIS_SCENE_ROOT / directory / "__init__.py"
    tree = repository_snapshot.trees[package]
    assert len(tree.body) == 1 and ast.get_docstring(tree), (
        f"{package} must contain only a docstring"
    )


TENNIS_SCENE_DEPENDENCY_RULES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "runtime": (
        "pipeline/runtime",
        ("pipeline.components", "pipeline.recipes", "human_annotation", "visualization"),
        (),
    ),
    "components": ("pipeline/components", ("human_annotation", "visualization"), ()),
    "ground-truth": (
        "ground_truth", ("pipeline", "multiview_pose", "multiview_tracking", "multiview_scene"), (),
    ),
    "analytics": (
        "analytics", ("ball_events", "human_annotation", "generate_dataset", "visualization", "pipeline", "configuration"),
        tuple(TENNIS_SCENE_ANALYTICS_IMPORT_ALLOWLIST),
    ),
    "human-annotation": ("human_annotation", ("generate_dataset",), ("generate_dataset.manifest",)),
    "dataset": ("generate_dataset", ("human_annotation",), ()),
}


@pytest.mark.parametrize(
    ("directory", "forbidden", "allowed"),
    list(TENNIS_SCENE_DEPENDENCY_RULES.values()),
    ids=list(TENNIS_SCENE_DEPENDENCY_RULES),
)
def test_tennis_scene_dependency_boundaries(
    tennis_scene_imports: Mapping[Path, tuple[SceneImport, ...]],
    directory: str,
    forbidden: tuple[str, ...],
    allowed: tuple[str, ...],
) -> None:
    """Check every module, including imports in functions and conditional branches."""
    source = TENNIS_SCENE_ROOT / directory
    forbidden_modules = tuple(f"{TENNIS_SCENE_MODULE}.{name}" for name in forbidden)
    allowed_modules = tuple(f"{TENNIS_SCENE_MODULE}.{name}" for name in allowed)
    violations: list[str] = []
    for path, imports in tennis_scene_imports.items():
        if not path.is_relative_to(source):
            continue
        for node, names in imports:
            target = next(
                (
                    name
                    for name in names
                    if any(_in_module(name, module) for module in forbidden_modules)
                    and not any(_in_module(name, module) for module in allowed_modules)
                ),
                None,
            )
            if target is not None:
                violations.append(f"{_source_reference(path, node)}: {target}")
    assert not violations, "forbidden tennis-scene dependencies:\n" + "\n".join(violations)


def _is_tennis_scene_cli(module: str) -> bool:
    return _in_module(module, f"{TENNIS_SCENE_MODULE}.scripts") or (
        "__main__" in module.split(".")
    )


def test_tennis_scene_libraries_do_not_import_cli(
    tennis_scene_imports: Mapping[Path, tuple[SceneImport, ...]],
) -> None:
    violations = [
        f"{_source_reference(path, node)}: {name}"
        for path, imports in tennis_scene_imports.items()
        if path.is_relative_to(TENNIS_SCENE_ROOT)
        and not _is_tennis_scene_cli(_source_module_name(path))
        for node, names in imports
        for name in names
        if _is_tennis_scene_cli(name)
    ]
    assert not violations, "tennis-scene libraries importing CLI modules:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    ("relative", "injected", "rule", "target"),
    [
        pytest.param(
            "pipeline/runtime/runner.py",
            'import importlib\nimportlib.import_module("src.tennis_scene.pipeline.recipes.standard")',
            "runtime", "src.tennis_scene.pipeline.recipes.standard", id="runtime-absolute",
        ),
        pytest.param(
            "pipeline/runtime/runner.py",
            'from importlib import import_module as load\n'
            'load(name="..recipes.standard", package="src.tennis_scene.pipeline.runtime")',
            "runtime", "src.tennis_scene.pipeline.recipes.standard", id="aliased-relative-package",
        ),
        pytest.param(
            "ground_truth/reader.py",
            'if False:\n    __import__("src.tennis_scene.pipeline.components.ball.ball_detection")',
            "ground-truth", "src.tennis_scene.pipeline.components.ball.ball_detection", id="conditional-builtin",
        ),
        pytest.param(
            "archive.py",
            'import importlib as il\ndef load_cli():\n    il.import_module(".scripts.run_pipeline", __package__)',
            "cli", "src.tennis_scene.scripts.run_pipeline", id="lazy-library-to-cli",
        ),
        pytest.param(
            "pipeline/runtime/runner.py",
            'from importlib import import_module\nimport_module("..runner", __package__)',
            "removed", "src.tennis_scene.pipeline.runner", id="retired-relative-runner",
        ),
        pytest.param(
            "archive.py",
            '__import__("runner", {"__package__": "src.tennis_scene.pipeline.runtime"}, level=2)',
            "removed", "src.tennis_scene.pipeline.runner", id="retired-builtin-relative-runner",
        ),
        pytest.param(
            "analytics/visual_labels.py",
            'def load_reader():\n    import src.tennis_scene.human_annotation.web',
            "analytics", "src.tennis_scene.human_annotation.web", id="analytics-lazy-web",
        ),
        pytest.param(
            "analytics/metrics.py",
            'import src.tennis_scene.generate_dataset.pseudo_annotation',
            "analytics", "src.tennis_scene.generate_dataset.pseudo_annotation", id="analytics-dataset-runner",
        ),
        pytest.param(
            "analytics/metrics.py",
            'from builtins import __import__ as load\n'
            'load("src.tennis_scene.pipeline", fromlist=["orchestration"])',
            "analytics", "src.tennis_scene.pipeline", id="analytics-builtin-fromlist",
        ),
        pytest.param(
            "archive.py",
            'from importlib import import_module\ndef extension(name):\n    import_module(name)',
            "unresolved", "import_module(name)", id="computed-target",
        ),
    ],
)
def test_tennis_scene_import_checks_reject_injected_dependencies(
    repository_snapshot: _RepositorySnapshot,
    relative: str,
    injected: str,
    rule: str,
    target: str,
) -> None:
    path = TENNIS_SCENE_ROOT / relative
    source = repository_snapshot.texts[path]

    def check(tree: ast.Module) -> None:
        imports = {path: tuple(_tennis_scene_imports(path, tree))}
        if rule in TENNIS_SCENE_DEPENDENCY_RULES:
            test_tennis_scene_dependency_boundaries(imports, *TENNIS_SCENE_DEPENDENCY_RULES[rule])
        else:
            checks = {
                "cli": test_tennis_scene_libraries_do_not_import_cli,
                "removed": test_tennis_scene_removed_modules_have_no_imports,
                "unresolved": test_tennis_scene_dynamic_import_targets_are_explicit,
            }
            checks[rule](imports)

    with pytest.raises(AssertionError, match=re.escape(target)):
        check(ast.parse(f"{source}\n\n{injected}\n"))
    check(repository_snapshot.trees[path])


@pytest.mark.parametrize(
    ("injected", "reported"),
    [
        (
            'from .schema import SceneResult\n__all__ = ["SceneResult"]',
            "src.tennis_scene.archive.SceneResult",
        ),
        (
            'from .schema import SceneResult as PublicScene',
            "src.tennis_scene.archive.PublicScene",
        ),
        (
            'from .schema import SceneResult as _Scene\nPublicScene = _Scene',
            "src.tennis_scene.archive.PublicScene",
        ),
    ],
)
def test_tennis_scene_reexport_check_rejects_injected_aliases(
    injected: str, reported: str,
) -> None:
    path = TENNIS_SCENE_ROOT / "archive.py"
    violations = _unexpected_tennis_scene_reexports(path, ast.parse(injected))
    assert violations == [f"{reported}: use src.tennis_scene.schema.SceneResult directly"]
    assert not _unexpected_tennis_scene_reexports(path, ast.parse("class SceneResult: pass"))


@pytest.mark.parametrize(
    ("reader", "forbidden"),
    [
        (
            "analytics.ingest.score_adapter",
            (
                "pipeline.orchestration", "pipeline.runtime", "pipeline.components", "pipeline.recipes",
                "configuration", "human_annotation.export", "human_annotation.web",
                "generate_dataset.pseudo_annotation",
            ),
        ),
        (
            "analytics.visual_labels",
            ("analytics.hitter", "analytics.hitter_v4", "visualization.blender.export"),
        ),
    ],
)
def test_tennis_scene_shared_readers_do_not_load_application_code(
    reader: str, forbidden: tuple[str, ...],
) -> None:
    """Check import-time effects of package initializers for these shared readers."""
    result = subprocess.run(
        [sys.executable, "-c", (
            "import importlib, sys\n"
            "importlib.import_module(sys.argv[1])\n"
            "print(*sorted(sys.modules), sep='\\n')"
        ), f"{TENNIS_SCENE_MODULE}.{reader}"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    modules = result.stdout.splitlines()
    unexpected = [
        name for name in modules
        if any(_in_module(name, f"{TENNIS_SCENE_MODULE}.{target}") for target in forbidden)
    ]
    assert not unexpected, f"{reader} loaded unexpected modules: {unexpected}"


def test_task_local_generation_and_chunk_consumers_remain_supported() -> None:
    missing = sorted(
        module
        for module in SUPPORTED_TASK_LOCAL_MODULES
        if _module_path(module) is None
    )

    assert not missing, "supported task-local modules are missing:\n" + "\n".join(
        missing
    )


def test_court_view_geometry_and_transform_authorities_are_centralized(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    definitions: dict[str, set[str]] = {
        symbol: set() for symbol in COURT_VIEW_SYMBOL_AUTHORITIES
    }
    for path in repository_snapshot.python_files:
        relative_path = str(path.relative_to(REPOSITORY_ROOT))
        tree = repository_snapshot.trees[path]
        for node in tree.body:
            bindings: set[str] = set()
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                bindings.add(node.name)
            elif isinstance(node, ast.Assign):
                bindings.update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                bindings.add(node.target.id)
            for binding in bindings & COURT_VIEW_SYMBOL_AUTHORITIES.keys():
                definitions[binding].add(relative_path)

    violations = [
        f"{symbol}: expected only {expected}, found {sorted(definitions[symbol])}"
        for symbol, expected in COURT_VIEW_SYMBOL_AUTHORITIES.items()
        if definitions[symbol] != {expected}
    ]
    assert not violations, "Court-view authority violations:\n" + "\n".join(violations)


def test_compatibility_symbols_are_not_defined_or_reexported(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    violations: list[str] = []
    for path in repository_snapshot.python_files:
        tree = repository_snapshot.trees[path]
        for node in tree.body:
            bindings: set[str] = set()
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                bindings.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                bindings.update(
                    alias.asname or alias.name.rsplit(".", maxsplit=1)[-1]
                    for alias in node.names
                )
            elif isinstance(node, ast.Assign):
                bindings.update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                bindings.add(node.target.id)
            for binding in bindings & PROHIBITED_SYMBOLS:
                violations.append(f"{_source_reference(path, node)}: {binding}")
    assert not violations, "compatibility symbols:\n" + "\n".join(violations)


def test_compatibility_declarations_and_unused_private_forwarders_are_absent(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    reference_trees = repository_snapshot.trees.values()
    referenced_names = _referenced_member_names(reference_trees)
    violations: list[str] = []
    for path in repository_snapshot.python_files:
        tree = repository_snapshot.trees[path]
        for node in ast.walk(tree):
            if isinstance(
                node,
                (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            ) and _declaration_retains_compatibility(node):
                violations.append(
                    f"{_source_reference(path, node)} {node.name}: "
                    "declaration explicitly retains compatibility"
                )
        for member in _unused_private_forwarders(tree, referenced_names):
            violations.append(
                f"{_source_reference(path, member)} {member.name}: "
                "unused private pure-forwarding member"
            )
    assert not violations, "compatibility declarations/forwarders:\n" + "\n".join(
        violations
    )


def test_compatibility_forwarder_policy_controls_are_bounded() -> None:
    positive = ast.parse(
        '''
class LegacyAdapter:
    @property
    def _legacy_value(self):
        """Value preserved as the old spelling for compatibility."""
        return self.canonical_value

    def _legacy_call(self, value, **kwargs):
        return self.canonical_call(value, **kwargs)
'''
    )
    positive_references = _referenced_member_names((positive,))
    assert {
        member.name
        for member in _unused_private_forwarders(positive, positive_references)
    } == {"_legacy_call", "_legacy_value"}
    assert any(
        isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_legacy_value"
        and _declaration_retains_compatibility(node)
        for node in ast.walk(positive)
    )
    for docstring in (
        "Retaining this old adapter for compatibility.",
        "Kept for compatibility.",
        "Preserved under its former name for compatibility.",
    ):
        declaration = ast.parse(
            f'def legacy():\n    """{docstring}"""\n    pass\n'
        ).body[0]
        assert isinstance(declaration, ast.FunctionDef)
        assert _declaration_retains_compatibility(declaration)

    allowed = ast.parse(
        '''
class ActiveAdapters:
    def _invoked_adapter(self, value):
        return self.canonical_call(value)

    def _transforming_adapter(self, value):
        """Transforms input without retaining a compatibility fallback."""
        return self.canonical_call(value + 1)

    def run(self, value):
        return self._invoked_adapter(value)
'''
    )
    allowed_references = _referenced_member_names((allowed,))
    assert not _unused_private_forwarders(allowed, allowed_references)
    assert not any(
        isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and _declaration_retains_compatibility(node)
        for node in ast.walk(allowed)
    )


def test_static_src_import_modules_exist(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    missing: list[str] = []
    for path in repository_snapshot.reference_python_files:
        tree = repository_snapshot.trees[path]
        for node in ast.walk(tree):
            modules: tuple[str, ...] = ()
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = (node.module,)
            for module in modules:
                if module == "src" or not module.startswith("src."):
                    continue
                if _module_path(module) is None:
                    missing.append(f"{_source_reference(path, node)}: {module}")
    assert not missing, "unresolved repository imports:\n" + "\n".join(missing)


_SCENE_CONFIGURATION = "src.tennis_scene.configuration"


def _configuration_owned_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            # A bare name or attribute on the right-hand side aliases a binding.
            if node.value is None or isinstance(node.value, (ast.Name, ast.Attribute)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(_assigned_names(target))
    return names


def _configuration_import_violations(
    trees: Mapping[Path, ast.Module], paths: Iterable[Path]
) -> list[str]:
    directory = REPOSITORY_ROOT.joinpath(*_SCENE_CONFIGURATION.split("."))
    owned_names = {
        _source_module_name(path): _configuration_owned_names(tree)
        for path, tree in trees.items()
        if path.parent == directory and path.name != "__init__.py"
    }
    violations: list[str] = []
    for path in paths:
        module = _source_module_name(path)
        for node in ast.walk(trees[path]):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = _absolute_import_module(
                current_module=module,
                current_path=path,
                imported_module=node.module,
                level=node.level,
            )
            if target == _SCENE_CONFIGURATION:
                violations.append(f"{_source_reference(path, node)}: {target}")
            elif target.startswith(f"{_SCENE_CONFIGURATION}."):
                defined = owned_names.get(target, set())
                violations.extend(
                    f"{_source_reference(path, node)}: {target}.{alias.name} is not defined there"
                    for alias in node.names
                    if alias.name not in defined
                )
    return violations


def test_tennis_scene_configuration_consumers_import_from_domain_modules(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    former_file = REPOSITORY_ROOT.joinpath(*_SCENE_CONFIGURATION.split(".")).with_suffix(
        ".py"
    )
    assert not former_file.exists(), "the monolithic configuration module still exists"
    violations = _configuration_import_violations(
        repository_snapshot.trees, repository_snapshot.reference_python_files
    )
    assert not violations, (
        "import tennis-scene configuration symbols from their owning modules:\n"
        + "\n".join(violations)
    )


def test_configuration_consumer_rejects_a_forwarded_paths_schema(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    consumer = REPOSITORY_ROOT / "src/tennis_scene/scripts/export_blender.py"
    direct_import = f"from {_SCENE_CONFIGURATION}.common import PATHS_SCHEMA"
    forwarded_import = f"from {_SCENE_CONFIGURATION}.pipeline import PATHS_SCHEMA"
    assert not _configuration_import_violations(
        {**repository_snapshot.trees, consumer: ast.parse(direct_import)}, (consumer,)
    )
    violations = _configuration_import_violations(
        {**repository_snapshot.trees, consumer: ast.parse(forwarded_import)}, (consumer,)
    )
    assert violations == [
        f"{consumer.relative_to(REPOSITORY_ROOT)}:1: "
        f"{_SCENE_CONFIGURATION}.pipeline.PATHS_SCHEMA is not defined there"
    ]


def _hydra_target_exists(target: str, trees: Mapping[Path, ast.Module]) -> bool:
    """Check the module and the callable that Hydra instantiates within it."""
    module, _, symbol = target.rpartition(".")
    path = _module_path(module)
    if path is None or path not in trees:
        return False
    return any(
        isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == symbol
        for node in trees[path].body
    )


def test_hydra_target_requires_a_declared_callable() -> None:
    module = "src.utils.hydra"
    path = _module_path(module)
    assert path is not None
    trees = {path: ast.parse("class Guard: pass\ndef create(): pass\nvalue = 1")}
    assert _hydra_target_exists(f"{module}.Guard", trees)
    assert _hydra_target_exists(f"{module}.create", trees)
    assert not _hydra_target_exists(f"{module}.Missing", trees)
    assert not _hydra_target_exists(f"{module}.value", trees)
    assert not _hydra_target_exists(f"{module}.absent.Guard", trees)


def test_repository_cli_and_dynamic_target_modules_exist(
    repository_snapshot: _RepositorySnapshot,
) -> None:
    cli = re.compile(r"\bpython(?:3)?\s+-m\s+(src(?:\.[A-Za-z_]\w*)+)")
    hydra_target = re.compile(r"(?m)^\s*_target_:\s*['\"]?(src(?:\.[A-Za-z_]\w*)+)")
    discovered: list[tuple[Path, str]] = []
    missing: list[str] = []
    for path in repository_snapshot.consumer_files:
        text = repository_snapshot.texts[path]
        for pattern in (cli, hydra_target):
            for match in pattern.finditer(text):
                module = match.group(1)
                discovered.append((path, module))
                exists = (
                    _module_path(module) is not None
                    if pattern is cli
                    else _hydra_target_exists(module, repository_snapshot.trees)
                )
                if not exists:
                    missing.append(f"{path.relative_to(REPOSITORY_ROOT)}: {module}")

    assert discovered, "consumer scan found no CLI or dynamic-target modules"
    assert not missing, "unresolved CLI/dynamic modules:\n" + "\n".join(missing)


def test_repository_snapshot_is_fresh_and_detects_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = tmp_path / "src/domain/probe.py"
    probe.parent.mkdir(parents=True)
    probe.write_text("before = 1\n", encoding="utf-8")
    relatives = (
        "src/__init__.py",
        "src/domain/probe.py",
        "src/submodules/vendor/probe.py",
        "src/utils/models/components/ops/msda/vendor/probe.py",
        "scripts/probe.py",
        "tests/test_reference.py",
        "tests/benchmarks/probe.py",
        "tests/fixtures/config.yaml",
    )
    for relative in relatives:
        path = tmp_path / relative
        if path != probe:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
    scans = 0
    parsed: list[str] = []
    parse = ast.parse

    def inventory(*_arguments: str) -> tuple[str, ...]:
        nonlocal scans
        scans += 1
        return relatives

    def count_parse(text: str, *, filename: str) -> ast.Module:
        parsed.append(filename)
        return parse(text, filename=filename)

    monkeypatch.setattr(sys.modules[__name__], "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "_git_paths", inventory)
    monkeypatch.setattr(ast, "parse", count_parse)
    first = _scan_repository()
    assert first.python_files == (probe,)
    reference_files = tuple(
        tmp_path / relative
        for relative in (
            "src/__init__.py",
            "src/domain/probe.py",
            "scripts/probe.py",
            "tests/test_reference.py",
            "tests/benchmarks/probe.py",
        )
    )
    assert first.reference_python_files == reference_files
    assert first.consumer_files == (
        tmp_path / "src/__init__.py",
        probe,
        tmp_path / "scripts/probe.py",
        tmp_path / "tests/benchmarks/probe.py",
    )
    first.assert_unchanged()
    probe.write_text("after = 22\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="snapshot source changed"):
        first.assert_unchanged()
    second = _scan_repository()
    assert first.texts[probe] == "before = 1\n"
    assert second.texts[probe] == "after = 22\n"
    assert scans == 2 and parsed == [str(path) for path in reference_files] * 2
    with pytest.raises(TypeError):
        cast(dict[Path, str], second.texts)[probe] = "changed"
    with pytest.raises(TypeError):
        cast(dict[Path, ast.Module], second.trees)[probe] = first.trees[probe]
    second.assert_unchanged()
    second.trees[probe].body.clear()
    with pytest.raises(AssertionError, match="shared repository AST mutated"):
        second.assert_unchanged()
