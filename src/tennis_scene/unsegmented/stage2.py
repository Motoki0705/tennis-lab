"""Run the multiview pose, tracking and body recipe on detector-derived windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from src.submodules.configuration import BodyRuntimeConfig
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.multiview_pose.inputs import PinnedCourtSide, read_saved_inputs
from src.tennis_scene.multiview_pose.reconstruct import DEFAULT_CONFIG, reconstruct
from src.tennis_scene.multiview_pose.storage import publish_candidates
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import (
    INPUT_NODE,
    FrozenInputs,
    assemble_players,
)
from src.tennis_scene.multiview_scene.recipe import (
    PreparedClip,
    adapter_settings,
    make_clip_execution,
    prepare_store,
)
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.multiview_tracking.storage import read_tracks, track_store
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsOutput
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    describe_camera_geometry,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    PreparedDatasetClip,
    prepare_video_inputs,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.pipeline.provenance.video_artifact import store_lock
from src.tennis_scene.pipeline.runtime.batching import BatchConfig, BatchSizes
from src.tennis_scene.pipeline.runtime.execution_plan import ExecutionPlan
from src.tennis_scene.pipeline.runtime.model_assets import BodyModelConfig
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.video_court.drift_build import rebind_fixed_video_court
from src.tennis_scene.pipeline.video_court.policy import apply_drift_policy
from src.tennis_scene.pipeline.video_court.store import (
    VideoCourtArtifact,
    VideoCourtStore,
)
from src.tennis_scene.pipeline.video_court_side.inputs import PinnedSideInputs
from src.tennis_scene.pipeline.video_court_side.prepare import build_video_court_side
from src.tennis_scene.unsegmented.ball import (
    load_component,
    load_detector_points,
    triangulate_clip,
)
from src.tennis_scene.unsegmented.components import (
    BALL_STAGES,
    execute_components,
    runtime_config,
)
from src.tennis_scene.unsegmented.media import (
    MEDIA_BINDING,
    media_frame_span,
    media_inputs_digest,
    read_media_binding,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.io import json_value, load_json, write_json_atomic
from src.utils.paths import PROJECT_ROOT

_OBSERVATION_STAGES = frozenset(
    {
        "court_calibration",
        "ball_points",
        "person_pose_features",
        "person_appearance_features",
    }
)
STAGE2_LOCK = ".unsegmented-stage2.lock"
_UPSTREAM_PHASE = {
    "observations": "court",
    "tracks": "observations",
    "body": "tracks",
    "release": "body",
}


@dataclass(frozen=True)
class WindowInputs:
    dataset: Path
    video_id: str
    root: Path
    dataset_id: str
    dataset_sha256: str
    binding_sha256: str
    clips: tuple[PreparedDatasetClip, ...]

    @classmethod
    def open(cls, dataset: Path, video_id: str, output: Path) -> WindowInputs:
        dataset, output = dataset.resolve(), output.resolve()
        if output.is_relative_to(dataset) or dataset.is_relative_to(output):
            raise ValueError(
                "Window media dataset and reconstruction output must be separate"
            )
        index = dataset / "dataset.json"
        pin = dual_sha256(index)
        dataset_id, clips = prepare_video_inputs(dataset, video_id)
        binding, binding_pin = read_media_binding(
            dataset, dataset_id, video_id, "window"
        )
        previous_end = 0
        ordered = sorted(
            ((load_json(clip.inputs.manifest_path), clip) for clip in clips),
            key=lambda entry: entry[0]["global_start_sec"],
        )
        for manifest, clip in ordered:
            start, end = media_frame_span(manifest, binding)
            if (
                not clip.inputs.record.clip_name.startswith("window_")
                or previous_end > start
            ):
                raise ValueError(
                    "Window dataset must contain ordered, disjoint detector windows"
                )
            previous_end = end
        if dual_sha256(index) != pin:
            raise ValueError("Window dataset inventory changed")
        return cls(
            dataset,
            video_id,
            output,
            dataset_id,
            pin,
            binding_pin,
            tuple(clip for _, clip in ordered),
        )

    @property
    def inputs_sha256(self) -> str:
        return media_inputs_digest(self.dataset_sha256, self.binding_sha256, self.clips)

    def receipt(self, phase: str) -> tuple[dict[str, Any], str]:
        path = self.root / f"{phase}.json"
        if not path.is_file():
            raise ValueError(f"Missing {phase} receipt; complete that phase first")
        pin = dual_sha256(path)
        record: dict[str, Any] = load_json(path)
        if (
            record.get("status") != "complete"
            or record.get("inputs_sha256") != self.inputs_sha256
            or dual_sha256(path) != pin
        ):
            raise ValueError(
                f"{phase} must complete on this version of the window dataset"
            )
        if (upstream := _UPSTREAM_PHASE.get(phase)) is not None:
            _, upstream_pin = self.receipt(upstream)
            if record.get("upstream_sha256") != upstream_pin:
                raise ValueError(
                    f"{phase} refers to a superseded {upstream} receipt; rerun {phase}"
                )
        return record, pin

    def assert_unchanged(self) -> None:
        for clip in self.clips:
            clip.inputs.snapshot.assert_unchanged()
        if (
            dual_sha256(self.dataset / "dataset.json") != self.dataset_sha256
            or dual_sha256(self.dataset / MEDIA_BINDING) != self.binding_sha256
        ):
            raise ValueError("Window dataset changed during reconstruction")

    def complete(self, phase: str, began: float, **values: Any) -> None:
        self.assert_unchanged()
        write_json_atomic(
            self.root / f"{phase}.json",
            {
                "status": "complete",
                "dataset_sha256": self.dataset_sha256,
                "inputs_sha256": self.inputs_sha256,
                "git_head": source_commit(),
                "wall_seconds": perf_counter() - began,
                **values,
            },
        )

    @property
    def clip_ids(self) -> set[str]:
        return {clip.inputs.record.clip_id for clip in self.clips}


def prepare_court(inputs: WindowInputs, base: Path, pin: str, workers: int) -> None:
    began = perf_counter()
    court = rebind_fixed_video_court(
        VideoCourtStore(base).load(pin),
        tuple(clip.media.source for clip in inputs.clips),
        dataset_id=inputs.dataset_id,
        video_id=inputs.video_id,
        output=inputs.root / "court",
        workers=workers,
    )
    inputs.complete(
        "court",
        began,
        artifact_digest=court.digest,
        base_digest=pin,
        drift={
            cam: {
                key: {
                    "measurement_status": report["status"],
                    "reason": report["reason"],
                    "execution_status": apply_drift_policy(
                        report, "warn", common_status=value["status"]
                    )["status"],
                }
                for key, report in value["clips"].items()
            }
            for cam, value in court.cameras.items()
        },
    )


def window_court(inputs: WindowInputs) -> tuple[VideoCourtArtifact, str]:
    receipt, pin = inputs.receipt("court")
    return VideoCourtStore(inputs.root / "court").load(receipt["artifact_digest"]), pin


def observe(
    inputs: WindowInputs,
    checkpoint_root: Path,
    device: str,
    overrides: list[str],
) -> None:
    court, court_pin = window_court(inputs)
    prefix_options = [*overrides, "gvhmr.enabled=false"]
    base = runtime_config(checkpoint_root, device, prefix_options)
    directory = base.resolver.relative(PathRole.ARTIFACT, court.root).as_posix()
    cfg = runtime_config(
        checkpoint_root,
        device,
        [
            *prefix_options,
            "court_kp.mode=video_shared",
            "court_kp.video_shared.action=load",
            f"court_kp.video_shared.directory={directory}",
            f"court_kp.video_shared.dataset_id={inputs.dataset_id}",
            f"court_kp.video_shared.video_id={inputs.video_id}",
            f"court_kp.video_shared.artifact_digest={court.digest}",
        ],
    )
    if (
        cfg.direct_annotation is not None
        or cfg.ball_detection is None
        or cfg.ball_method != "model"
        or cfg.recipe != "standard"
        or cfg.merge_duplicate_person_boxes
        or not cfg.enabled["person_observations"]
        or not cfg.enabled["ball_detection"]
        or cfg.player_identity_linking is not None
        or cfg.cache_source != "execute"
        or any(cfg.component_sources[stage] != "execute" for stage in BALL_STAGES)
    ):
        raise ValueError(
            "Window observations require the standard raw-row people and ball detector recipe; ball annotation and load overrides are unsupported"
        )
    sizes = BatchSizes(
        dino=cfg.people.detector_runtime.batch_size,
        vitpose=cfg.people.pose_runtime.batch_size,
        clip=cfg.people.runtime.clip_reid.batch_size,
    )
    execute_components(
        inputs.dataset,
        inputs.video_id,
        inputs.root / "observations",
        inputs.root / "observations.json",
        cfg,
        _OBSERVATION_STAGES,
        court=court,
        upstream_sha256=court_pin,
        batching=BatchConfig(
            enabled=True,
            sizes=sizes,
            max_pending_items=max(32, sizes.dino, sizes.vitpose, sizes.clip),
        ),
    )


def _body_config(cfg: PipelineRuntimeConfig) -> MultiviewSceneConfig:
    people = cfg.people
    return MultiviewSceneConfig(
        BodyModelConfig(
            people.hmr2_checkpoint,
            people.gvhmr_checkpoint,
            people.body_models_dir,
            people.smpl_assets,
            BodyRuntimeConfig(
                people.runtime.device,
                people.runtime.hmr2,
                people.runtime.static_cam,
                people.runtime.gvhmr,
            ),
        ),
        cfg.tracking.features,
        cfg.sampling_max_frames,
        cfg.human_vis_threshold,
        cfg.player_placement,
        cfg.player_reprojection_px,
    )


def _assemble_tracked_clip(
    inputs: WindowInputs,
    clip: PreparedDatasetClip,
    observations: StoreReader,
    points: dict[str, BallPointsOutput],
    side: PinnedCourtSide,
    cfg: PipelineRuntimeConfig,
    players_per_side: int,
) -> FrozenInputs:
    source = clip.media.source
    key = source.clip_id
    saved = read_saved_inputs(observations.root, side)
    if saved.observations.source != source:
        raise ValueError(f"{key}: observations differ from the pinned window")
    poses = reconstruct(saved.observations, DEFAULT_CONFIG)
    candidates = inputs.root / "candidates" / key
    pose_ref = publish_candidates(
        candidates, observations.root, saved, poses, DEFAULT_CONFIG
    )
    tracks = inputs.root / "tracks" / key
    track_ref = track_store(
        candidates,
        tracks,
        TrackingConfig(players_per_side=players_per_side),
        expected_artifact_id=pose_ref.artifact_id,
        observations=observations.root,
    )
    tracked = read_tracks(tracks, expected_artifact_id=track_ref.artifact_id)
    people = assemble_players(
        source,
        tracked,
        poses,
        saved.observations.detections,
        saved.observations.poses,
        players_per_side=players_per_side,
        threshold=cfg.human_vis_threshold,
        crops=cfg.tracking.features,
        require_full_roster=False,
    )
    calibration_ref = observations.references["court_calibration"]
    calibration = load_component(
        observations.root,
        "court_calibration",
        source,
        calibration_ref,
        CourtCalibrationOutput,
        "local_court_calibration",
        1,
    )
    cameras = saved.observations.cameras
    turns = tuple(saved.court_side["view_half_turns"])
    alignment = CameraAlignmentOutput(
        describe_camera_geometry(
            calibration.calibration,
            calibration.reference_camera,
            turns,
            cameras,
            {"source": "video_shared_ball", **saved.court_side},
        )
    )
    ball_refs = {
        cam: observations.references[f"ball_points/{cam}"] for cam in source.camera_ids
    }
    ball = triangulate_clip(
        source,
        points,
        cameras,
        reprojection_px=cfg.ball_reprojection_px,
        min_frames=cfg.ball_min_frames,
    )
    observations.assert_unchanged()
    pins = {
        "source_sha256": observations.source_sha256,
        "legacy_index_sha256": dual_sha256(observations.index_path),
        "calibration": calibration_ref,
        "alignment": saved.court_side,
        "ball": ball_refs,
        "ball_settings": {
            "reprojection_px": cfg.ball_reprojection_px,
            "min_frames": cfg.ball_min_frames,
        },
        "tracking": json_value(track_ref),
        "candidates": json_value(pose_ref),
        "observations": json_value(saved.references),
        "appearance": {
            cam: observations.references[f"person_appearance_features/{cam}"]
            for cam in source.camera_ids
        },
        "players_per_side": players_per_side,
        "missing_player_slots": list(tracked.selection.missing_per_side),
    }
    return FrozenInputs(people, alignment, calibration, ball, pins)


def prepare_tracks(
    inputs: WindowInputs,
    cfg: PipelineRuntimeConfig,
    players_per_side: int,
) -> None:
    began = perf_counter()
    court, _ = window_court(inputs)
    receipt, observations_pin = inputs.receipt("observations")
    if receipt["clips"].keys() != inputs.clip_ids or cfg.court_side_evidence != "ball":
        raise ValueError(
            "Stage 2 tracking requires a complete observation receipt and ball-based court side"
        )
    roots = {key: inputs.root / "observations" / key for key in inputs.clip_ids}
    readers = {key: StoreReader(root / "scene.json") for key, root in roots.items()}
    for key, reader in readers.items():
        refs = {node: row["reference"] for node, row in receipt["clips"][key].items()}
        if refs != reader.references:
            raise ValueError(
                f"{key}: active observations changed since the detector run"
            )
    points = {
        clip.media.source.clip_id: load_detector_points(
            readers[clip.media.source.clip_id].root,
            clip.media.source,
            readers[clip.media.source.clip_id].references,
        )
        for clip in inputs.clips
    }
    side_root = inputs.root / "side"
    implementation = document_digest(source_digests(PROJECT_ROOT / "src"))
    side = build_video_court_side(
        {key: PinnedSideInputs.from_store(root) for key, root in roots.items()},
        court=court,
        directory=side_root,
        thresholds=cfg.court_side,
        max_frames=cfg.sampling_max_frames,
        code_identity=implementation,
    )
    pinned = PinnedCourtSide.load(side_root, side.digest, court.root)
    records = {}
    for clip in inputs.clips:
        started = perf_counter()
        key = clip.inputs.record.clip_id
        reader = readers[key]
        frozen = _assemble_tracked_clip(
            inputs, clip, reader, points[key], pinned, cfg, players_per_side
        )
        prepared = prepare_store(
            inputs.root / "scenes" / key,
            clip.media.source,
            frozen,
            reader.index_path,
            adapter_settings(_body_config(cfg), implementation),
        )
        records[key] = {
            "reference": json_value(prepared.ref),
            "pins": prepared.pins,
            "player_sides": list(prepared.sides),
            "ball_valid_frames": int(frozen.ball.trajectory.valid.sum()),
            "seconds": perf_counter() - started,
        }
        print(
            f"{key}: {len(prepared.sides)} selected players; {records[key]['ball_valid_frames']} valid ball frames",
            flush=True,
        )
    inputs.complete(
        "tracks",
        began,
        clips=records,
        court_side_digest=side.digest,
        upstream_sha256=observations_pin,
    )


def recover_bodies(inputs: WindowInputs, cfg: PipelineRuntimeConfig) -> None:
    began = perf_counter()
    body_cfg = _body_config(cfg)
    tracked, tracks_pin = inputs.receipt("tracks")
    if tracked["clips"].keys() != inputs.clip_ids or not cfg.enabled["gvhmr"]:
        raise ValueError(
            "Body recovery requires every tracked window and GVHMR enabled"
        )
    implementation = document_digest(source_digests(PROJECT_ROOT / "src"))
    executions = []
    for clip in inputs.clips:
        source = clip.media.source
        key = source.clip_id
        row = tracked["clips"][key]
        index = inputs.root / "observations" / key / "scene.json"
        store = ClipStore(
            inputs.root / "scenes" / key, json_value(source), memory_entries=0
        )
        ref = ArtifactRef(**row["reference"])
        if (
            store.active(INPUT_NODE) != ref
            or dual_sha256(index) != row["pins"]["legacy_index_sha256"]
        ):
            raise ValueError(f"{key}: body inputs changed since tracking")
        prepared = PreparedClip(
            source, store, ref, row["pins"], tuple(row["player_sides"]), index
        )
        executions.append(
            make_clip_execution(prepared, body_cfg, implementation, prepare_only=False)
        )
    plan = ExecutionPlan(executions)
    PlanExecutor(plan).run()
    clips = {
        key: {
            "scene": json_value(plan.references[plan.scene_key(key)]),
            "nodes": {
                node: {
                    "seconds": plan.seconds.get((key, node)),
                    "status": plan.statuses[(key, node)],
                }
                for clip, node in plan.order
                if clip == key
            },
        }
        for key in inputs.clip_ids
    }
    inputs.complete(
        "body",
        began,
        clips=clips,
        upstream_sha256=tracks_pin,
    )


def run_phase(
    phase: str,
    inputs: WindowInputs,
    checkpoint_root: Path,
    device: str,
    overrides: list[str],
    players_per_side: int,
    base_court: Path | None,
    base_pin: str | None,
    workers: int,
) -> None:
    with store_lock(inputs.root, STAGE2_LOCK):
        inputs.assert_unchanged()
        if phase == "court":
            if base_court is None or base_pin is None:
                raise ValueError("Court preparation requires a pinned base court store")
            prepare_court(inputs, base_court, base_pin, workers)
        elif phase == "observe":
            observe(inputs, checkpoint_root, device, overrides)
        elif phase == "track":
            prepare_tracks(
                inputs,
                runtime_config(
                    checkpoint_root, "cpu", [*overrides, "court_side.evidence=ball"]
                ),
                players_per_side,
            )
        elif phase == "body":
            recover_bodies(inputs, runtime_config(checkpoint_root, device, overrides))
        else:
            raise ValueError(f"Unknown reconstruction phase {phase}")
