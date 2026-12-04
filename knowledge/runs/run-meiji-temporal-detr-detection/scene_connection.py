"""Connect saved TAQ observations to the standard camera-local pipeline stages."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from media_plan import MediaSeries
from protocol import EVALUATION_SHA256, RUN_DIR, SOURCE_SHA256
from score_standard_tracks import _camera_artifacts, load_track_pins
from sequence_contract import StepOutput
from sequence_outputs import read_receipt, read_sidecar

from src.submodules.configuration import BackendConfig, BatchedRuntimeConfig
from src.tasks.person_tracking.court_linking import LinkingConfig
from src.tasks.person_tracking.features import FeatureConfig
from src.tasks.person_tracking.sequence import TrackEvidence, TrackingConfig
from src.tasks.player_association.appearance.encoders import build_encoder
from src.tasks.player_association.appearance.sampling import CropSamplingConfig
from src.tasks.player_association.geometry.footpoints import FootpointConfig
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.evaluation.player_pose.bundle import load_manifest
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionModule,
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesModule,
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesModule,
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingInput,
    PersonTrackingModule,
    PersonTrackingOutput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionInput,
    PlayerSelectionModule,
    PlayerSelectionOutput,
)
from src.tennis_scene.pipeline.components.people.pose_estimation import (
    PoseEstimationInput,
    PoseEstimationModule,
)
from src.tennis_scene.pipeline.contracts import ComponentIO, SourceVideo
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceRuntime,
    ModelSpec,
    model_identities,
)
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.runtime.model_resources import appearance_model
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, restore_type
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic

CAMERA = "cam3"
MODES = ("decoder-retracked", "native-ids")


@dataclass(frozen=True)
class DetectionRows:
    detections: PersonDetectionOutput
    # Scores and boxes live in the v2 artifact. These arrays retain source-side lineage.
    decoder_indices: np.ndarray
    native_ids: np.ndarray | None


def adapt_sequence(
    video: SourceVideo, steps: list[StepOutput], official_score: float
) -> dict[str, DetectionRows]:
    """Use every display frame, including frames with no eligible rows."""
    if [step.source_frame for step in steps] != list(range(video.num_frames)):
        raise ValueError("Expected all source frames in display order")
    decoder_keep = [step.raw.scores >= official_score for step in steps]
    native_keep = [step.tracks.origin == 0 for step in steps]
    rows = {}
    for mode, keep, streams in zip(
        MODES,
        (decoder_keep, native_keep),
        ([step.raw for step in steps], [step.tracks for step in steps]),
        strict=True,
    ):
        offsets = np.r_[0, np.cumsum([mask.sum() for mask in keep], dtype=np.int64)]
        rows[mode] = DetectionRows(
            PersonDetectionOutput(
                video.camera_id,
                offsets,
                np.concatenate(
                    [
                        stream.boxes_xyxy[mask]
                        for stream, mask in zip(streams, keep, strict=True)
                    ]
                ),
                np.concatenate(
                    [
                        stream.scores[mask]
                        for stream, mask in zip(streams, keep, strict=True)
                    ]
                ),
                np.arange(offsets[-1], dtype=np.int64),
            ),
            np.concatenate(
                [np.flatnonzero(mask) for mask in keep]
                if mode == MODES[0]
                else [
                    step.tracks.raw_index[mask]
                    for step, mask in zip(steps, keep, strict=True)
                ]
            ),
            None
            if mode == MODES[0]
            else np.concatenate(
                [
                    step.tracks.track_ids[mask]
                    for step, mask in zip(steps, keep, strict=True)
                ]
            ),
        )
    return rows


def native_tracks(
    video: SourceVideo,
    detections: PersonDetectionOutput,
    ids: np.ndarray,
    poses: PersonPoseFeaturesOutput,
    appearance: PersonAppearanceFeaturesOutput,
) -> PersonTrackingOutput:
    source_rows = require_alignment(video, detections, poses, appearance)
    if ids.shape != source_rows.shape or ids.dtype != np.int64 or (ids < 0).any():
        raise ValueError("Native IDs must align with the observed detection rows")
    track_ids, indices = np.unique(ids, return_inverse=True)
    frames = np.repeat(np.arange(video.num_frames), np.diff(detections.frame_offsets))
    if len(np.unique(np.column_stack((indices, frames)), axis=0)) != len(ids):
        raise ValueError("Duplicate native ID in a source frame")
    where = (indices, frames)
    shape = (len(track_ids), video.num_frames)
    observed = np.zeros(shape, bool)
    boxes = np.zeros((*shape, 4), np.float32)
    evidence_rows = np.full(shape, -1, np.int64)
    joints = np.zeros((*shape, 17, 3), np.float32)
    embeddings = np.zeros((*shape, appearance.embeddings.shape[-1]), np.float32)
    valid = np.zeros(shape, bool)
    observed[where] = True
    boxes[where] = detections.boxes_xyxy
    evidence_rows[where] = source_rows
    joints[where] = poses.keypoints
    embeddings[where] = appearance.embeddings
    valid[where] = appearance.appearance_valid
    return PersonTrackingOutput(
        video.camera_id,
        track_ids,
        boxes,
        observed,
        tuple((int(i),) for i in track_ids),
        (),
        TrackEvidence(
            evidence_rows,
            joints,
            embeddings,
            valid,
            appearance.encoder,
            appearance.encoder_identity,
        ),
    )


def _prepare(
    cohort: Path,
    sequence: Path,
    archive: Path,
    clip_number: str,
) -> tuple[
    SourceVideo,
    MediaSeries,
    StoreReader,
    dict[str, Any],
    dict[str, DetectionRows],
    dict[str, Any],
]:
    clip_id = f"video_000/clip_{clip_number}"
    manifest = load_manifest(cohort, expected_sha256=EVALUATION_SHA256)
    (clip,) = [row for row in manifest["clips"] if row["clip_id"] == clip_id]
    archive_clip = (
        archive / "inputs/dataset/videos" / clip_id.replace("/", "/clips/", 1)
    )
    store = StoreReader(archive_clip / "annotations/tennis_scene/scene.json")
    if (store.source["clip_id"], store.source_sha256) != (
        clip_id,
        clip["source_scene_index"]["source_sha256"],
    ):
        raise ValueError("The archived control comes from a different clip")
    (video_header,) = [
        row for row in store.source["videos"] if row["camera_id"] == CAMERA
    ]
    (media_pin,) = [row for row in clip["source_videos"] if row["camera_id"] == CAMERA]
    video = SourceVideo(
        **{**video_header, "path": archive_clip / "media" / f"{CAMERA}.mp4"}
    )
    if (
        any(
            video_header[key] != media_pin[key]
            for key in ("camera_id", "sha256", "num_frames", "fps")
        )
        or (video.width, video.height) != (clip["width"], clip["height"])
        or dual_sha256(video.path) != video.sha256
    ):
        raise ValueError("Archived media bytes or timeline differ from the cohort")
    series = MediaSeries(
        clip_id,
        CAMERA,
        video.path,
        media_pin,
        video.num_frames,
        (video.width, video.height),
        tuple(clip["evaluation_frames"]),
    )
    case = json.loads((RUN_DIR / "pt16/pt16-evidence.json").read_bytes())["cases"][
        "taq-pt16-stride1"
    ]
    receipt_sha = dual_sha256(sequence / "receipt.json")
    receipt = read_receipt(sequence)
    (entry,) = [
        row
        for row in receipt["input"]["series"]
        if (row["clip_id"], row["camera_id"]) == (clip_id, CAMERA)
    ]
    sidecar_sha = case["artifacts"]["sidecar"]["sha256"]
    if (
        receipt_sha != case["artifacts"]["sequence"]["sha256"]
        or receipt["settings"]["condition"] != "taq-pt16-stride1"
        or receipt["rows"]["sha256"] != sidecar_sha
        or receipt["input"]["source"]["manifest_sha256"] != SOURCE_SHA256
        or receipt["input"]["nominal_stride"] != 1
        or entry["media"] != media_pin
        or entry["requested_source_frames"] != list(range(video.num_frames))
        or entry["scoring_source_frames"] != list(series.score_frames)
    ):
        raise ValueError("TAQ standard stride 1 receipt differs from the pinned series")
    steps = [
        step
        for _, _, step in read_sidecar(
            sequence,
            receipt,
            selected={series.key(frame) for frame in range(video.num_frames)},
        )
    ]
    floor = receipt["settings"]["detector"]["thresholds"]["birth"]
    rows = adapt_sequence(video, steps, floor)
    pins = load_track_pins(RUN_DIR / "followup/standard-track-upstream.csv")
    descriptors, refs = _camera_artifacts(store, CAMERA, pins)
    for name in ("player_selection", "court_calibration", "pose_estimation"):
        node = name if name == "court_calibration" else f"{name}/{CAMERA}"
        descriptors[name] = store.descriptor(node)
        refs[name] = store.references[node]
    if (
        (refs["court_calibration"]["schema"], refs["court_calibration"]["version"])
        != ("local_court_calibration", 1)
        or (refs["player_selection"]["schema"], refs["player_selection"]["version"])
        != ("selected_player_tracks", 3)
        or descriptors["player_selection"]["dependencies"]
        != {"calibration": refs["court_calibration"], "tracks": refs["person_tracking"]}
        or descriptors["pose_estimation"]["dependencies"]
        != {"selection": refs["player_selection"]}
    ):
        raise ValueError(
            "Archived selection does not use the pinned calibration and tracks"
        )
    settings = {
        name: desc["identity"]["settings"] for name, desc in descriptors.items()
    }
    evidence = {
        "clip_id": clip_id,
        "camera_id": CAMERA,
        "source_frames": video.num_frames,
        "media": media_pin,
        "evaluation_sha256": EVALUATION_SHA256,
        "source_manifest_sha256": SOURCE_SHA256,
        "taq_receipt_sha256": receipt_sha,
        "taq_sidecar_sha256": sidecar_sha,
        "taq_gpu_head": receipt["provenance"]["execution_head"],
        "decoder_score_floor_inclusive": floor,
        "native_non_observed_rows_excluded": sum(
            int(np.count_nonzero(step.tracks.origin)) for step in steps
        ),
        "archived_scene_index_sha256": dual_sha256(store.index_path),
        "archived_artifacts": refs,
        "rows": {
            mode: len(value.detections.confidence) for mode, value in rows.items()
        },
    }
    return video, series, store, settings, rows, evidence


def build_modules(
    settings: dict[str, Any],
    vitpose_engine: Path,
    clip_engine: Path,
) -> tuple[
    PersonPoseFeaturesModule,
    PersonAppearanceFeaturesModule,
    PersonTrackingModule,
    PlayerSelectionModule,
    PoseEstimationModule,
]:
    root = RUN_DIR.parents[2]
    with initialize_config_dir(
        version_base="1.3", config_dir=str(root / "src/tennis_scene/configs")
    ):
        composed = compose(
            config_name="pipeline",
            overrides=[
                f"paths.project_root={root}",
                "device=cuda:0",
                "output_directory=temporal-connection",
            ],
        )
    cfg = PipelineRuntimeConfig.from_config(
        composed, bind_inputs=False, bind_event_detection=False
    )
    pose_settings, appearance_settings, track_settings, selection_settings = (
        settings[key]
        for key in (
            "person_pose_features",
            "person_appearance_features",
            "person_tracking",
            "player_selection",
        )
    )
    pose_options = pose_settings["runtime"]
    runtime = cfg.people.runtime
    runtime = replace(
        runtime,
        vitpose=replace(
            runtime.vitpose,
            flip_test=pose_options["flip_test"],
            batch_size=pose_options["batch_size"],
            precision=pose_options["precision"],
            engines=(vitpose_engine,),
        ),
        clip_reid=BatchedRuntimeConfig(
            appearance_settings["batch_size"], BackendConfig("fp16", (clip_engine,))
        ),
    )
    people = replace(cfg.people, runtime=runtime)
    profile = track_settings["profile"]
    features = FeatureConfig(**profile["features"])
    tracking = TrackingConfig(profile["method"], profile["encoder"], features)
    if people.pose != "vitpose-h" or tracking.identity() != profile:
        raise ValueError(
            "Current model or tracker settings differ from the archived profile"
        )
    pose = PersonPoseFeaturesModule(people, features)
    encoder = appearance_model(
        tracking.encoder,
        cfg.tracking_encoder_weights,
        cfg.device,
        partial(
            build_encoder,
            tracking.encoder,
            checkpoint=cfg.tracking_encoder_weights,
            checkpoint_root=cfg.roots.checkpoint_root,
            external_root=cfg.roots.external_asset_root,
            device=cfg.device,
        ),
        clip=runtime.clip_reid,
    )
    pose_spec = pose.model_specs()["pose"]
    for alias, model, archived in (
        ("pose", pose_spec, pose_settings),
        ("encoder", encoder, appearance_settings),
        ("encoder", encoder, selection_settings),
    ):
        actual = model_identities({alias: model}, file_identity)[alias]
        expected = archived["models"][alias]
        if any(
            actual[key] != expected[key]
            for key in ("architecture", "device", "dtype", "kind", "settings")
        ) or {key: asset["sha256"] for key, asset in actual["assets"].items()} != {
            key: asset["sha256"] for key, asset in expected["assets"].items()
        }:
            raise ValueError(
                f"{alias} model, settings or asset hashes differ from #2363"
            )
    emit_pose = PoseEstimationModule(people, require_evidence=True)
    if (
        selection_settings["encoder"] != tracking.encoder
        or dual_sha256(cfg.aflink_checkpoint)
        != track_settings["assets"]["aflink"]["sha256"]
        or json_value(emit_pose.cache_identity())
        != {
            key: value
            for key, value in settings["pose_estimation"].items()
            if key != "models"
        }
    ):
        raise ValueError(
            "Archived AFLink or selected-track pose contract does not match"
        )
    appearance = PersonAppearanceFeaturesModule(encoder, features)
    tracker = PersonTrackingModule(
        tracking,
        aflink_checkpoint=cfg.aflink_checkpoint,
        expected_pose=pose_spec,
        expected_encoder=encoder,
    )
    selection = PlayerSelectionModule(
        LinkingConfig(**selection_settings["rule"]),
        footpoints=FootpointConfig(**selection_settings["footpoints"]),
        sampling=CropSamplingConfig(**selection_settings["sampling"]),
        encoder=encoder,
        encoder_name=tracking.encoder,
        device=cfg.device,
        enabled=selection_settings["enabled"],
    )
    return pose, appearance, tracker, selection, emit_pose


def _publish(
    store: ClipStore,
    io: ComponentIO,
    value: Any,
    settings: dict[str, Any],
    dependencies: dict[str, ArtifactRef],
) -> tuple[Any, ArtifactRef]:
    if io.inputs.keys() != dependencies.keys() or any(
        (ref.schema, ref.version) != (io.inputs[port].schema, io.inputs[port].version)
        for port, ref in dependencies.items()
    ):
        raise ValueError(f"Wrong published dependency schemas for {io.name}")
    codec = ArtifactCodec(io.output_type)
    ref = store.publish(
        io.name,
        value,
        codec,
        schema=io.output_schema,
        version=io.version,
        identity={
            "settings": settings,
            "dependencies": dependencies,
            "source": store.source_key,
        },
        dependencies=dependencies,
        provenance={"origin": "taq_connection_replay"},
    )
    return store.load(ref, codec), ref


def _features(
    component: PersonPoseFeaturesModule | PersonAppearanceFeaturesModule,
    spec: dict[str, ModelSpec],
    video: SourceVideo,
    detections: dict[str, PersonDetectionOutput],
) -> dict[str, Any]:
    nodes = {mode: (component.io.name, mode) for mode in MODES}
    results = {}
    with InferenceRuntime({node: spec for node in nodes.values()}) as runtime:
        for mode, node in nodes.items():
            inputs = component.io.input_type(video, detections[mode])
            with runtime.node(node) as models:
                results[mode] = component.process_with_models(inputs, models)
    return results


def _archived_value(
    store: StoreReader,
    node: str,
    value_type: type[Any],
) -> Any:
    payload, _ = store.payload(node)
    return restore_type(payload, value_type)


def _summary(
    tracks: PersonTrackingOutput, selected: PlayerSelectionOutput
) -> dict[str, Any]:
    return {
        "tracks": len(tracks.track_ids),
        "track_observations": int(tracks.observed.sum()),
        "selected_raw_ids": tracks.track_ids[selected.selected.any(axis=1)].tolist(),
        "selected_groups": {
            str(ident): int(total)
            for ident, total in zip(
                selected.tracks.track_ids,
                selected.tracks.observed.sum(axis=1),
                strict=True,
            )
        },
        "selected_observations": int(selected.selected.sum()),
    }


def run(args: argparse.Namespace) -> None:
    from scene_connection_overlay import render_comparison

    video, series, archive, settings, rows, evidence = _prepare(
        args.cohort, args.sequence, args.archive, args.clip
    )
    if args.inputs_only:
        print(json.dumps(evidence, sort_keys=True))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    phases = {}

    def elapsed(name: str, previous: float) -> float:
        now = perf_counter()
        phases[name] = now - previous
        print(f"{name} complete in {phases[name]:.2f}s", flush=True)
        return now

    pose, appearance, tracker, selection, emit_pose = build_modules(
        settings, args.vitpose_engine.resolve(), args.clip_engine.resolve()
    )
    calibration = _archived_value(archive, "court_calibration", CourtCalibrationOutput)
    standard = _archived_value(
        archive, f"person_tracking/{CAMERA}", PersonTrackingOutput
    )
    previous = _archived_value(
        archive, f"player_selection/{CAMERA}", PlayerSelectionOutput
    )
    if not np.array_equal(previous.raw_track_ids, standard.track_ids):
        raise ValueError("Archived selection does not preserve the control track axis")
    if not any(
        view.camera.camera_id == CAMERA for view in calibration.calibration.views
    ):
        raise ValueError("The archived calibration does not cover the selected camera")
    now = elapsed("load_config_and_control", started)
    stores = {
        mode: ClipStore(
            args.output / mode,
            {"clip_id": series.clip_id, "videos": [video]},
            memory_entries=0,
        )
        for mode in MODES
    }
    artifact_refs: dict[str, dict[str, ArtifactRef]] = {mode: {} for mode in MODES}
    detections = {}
    for mode, store in stores.items():
        lineage = args.output / mode / "sidecar-row-map.npz"
        fields = {"decoder_index": rows[mode].decoder_indices}
        if rows[mode].native_ids is not None:
            fields["native_id"] = rows[mode].native_ids
        np.savez_compressed(lineage, **fields)
        detections[mode], artifact_refs[mode]["detections"] = _publish(
            store,
            PersonDetectionModule.io,
            rows[mode].detections,
            {
                "mode": mode,
                "taq_sidecar_sha256": evidence["taq_sidecar_sha256"],
                "decoder_score_floor": evidence["decoder_score_floor_inclusive"]
                if mode == MODES[0]
                else None,
                "sidecar_row_map_sha256": dual_sha256(lineage),
            },
            {},
        )
    specs = pose.model_specs()
    pose_rows = _features(pose, specs, video, detections)
    now = elapsed("vitpose", now)
    encoder_specs = appearance.model_specs()
    appearance_rows = _features(appearance, encoder_specs, video, detections)
    now = elapsed("clip", now)

    comparison = {"standard": (standard, previous)}
    output = {"standard": _summary(standard, previous)}
    for mode, store in stores.items():
        refs = artifact_refs[mode]
        source = {"detections": refs["detections"]}
        poses, refs["poses"] = _publish(
            store, pose.io, pose_rows[mode], settings["person_pose_features"], source
        )
        embeddings, refs["appearance"] = _publish(
            store,
            appearance.io,
            appearance_rows[mode],
            settings["person_appearance_features"],
            source,
        )
        if mode == MODES[0]:
            tracks = tracker.process(
                PersonTrackingInput(video, detections[mode], poses, embeddings)
            )
            profile = settings["person_tracking"]["profile"]
        else:
            ids = rows[mode].native_ids
            assert ids is not None
            tracks = native_tracks(video, detections[mode], ids, poses, embeddings)
            profile = {"source": "TAQ native camera-local IDs", "observation_origin": 0}
        tracks, refs["tracks"] = _publish(
            store,
            tracker.io,
            tracks,
            profile,
            {key: refs[key] for key in ("detections", "poses", "appearance")},
        )

        court_codec = ArtifactCodec(CourtCalibrationOutput)
        port = selection.io.inputs["calibration"]
        refs["calibration"] = store.publish(
            "court_calibration",
            calibration,
            court_codec,
            schema=port.schema,
            version=port.version,
            identity={"archived": evidence["archived_artifacts"]["court_calibration"]},
            dependencies={},
            provenance={"origin": "archived_2363_calibration"},
        )
        court = store.load(refs["calibration"], court_codec)
        selected, refs["selection"] = _publish(
            store,
            selection.io,
            selection.process(PlayerSelectionInput(video, court, tracks)),
            json_value(selection.cache_identity()),
            {key: refs[key] for key in ("calibration", "tracks")},
        )
        if (
            tracks.observed.any()
            and selected.diagnostics["appearance"]["source"]
            != "tracked_detection_features"
        ):
            raise ValueError("Selection did not use the track's verified CLIP evidence")
        observations, refs["pose_output"] = _publish(
            store,
            emit_pose.io,
            emit_pose.process(PoseEstimationInput(video, selected.tracks)),
            emit_pose.cache_identity(),
            {"selection": refs["selection"]},
        )
        if not np.array_equal(observations.observed[0], selected.tracks.observed.T):
            raise ValueError("Selected pose output changed the observed timeline")
        comparison[mode] = (tracks, selected)
        output[mode] = {
            **_summary(tracks, selected),
            "accepted": True,
            "pose_observations": int(observations.observed.sum()),
            "artifacts": refs,
            "appearance_features_valid": int(embeddings.appearance_valid.sum()),
            "row_map_sha256": dual_sha256(args.output / mode / "sidecar-row-map.npz"),
            "scene_index_sha256": dual_sha256(store.index_path),
        }
        now = elapsed(mode, now)

    overlay = render_comparison(args.cohort, series, comparison, args.output)
    elapsed("overlay", now)
    archive.assert_unchanged()
    receipt = {
        **evidence,
        "schema": "meiji_temporal_tennis_scene_connection_v1",
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "queue_job": os.environ["TENNIS_RUN_ID"],
        "methods": output,
        "overlay": overlay,
        "stage_seconds": phases,
        "asset_sha256": {
            "vitpose_checkpoint": settings["person_pose_features"]["models"]["pose"][
                "assets"
            ]["checkpoint"]["sha256"],
            "vitpose_engine_manifest": dual_sha256(args.vitpose_engine / "engine.json"),
            "vitpose_engine_plan": settings["person_pose_features"]["models"]["pose"][
                "assets"
            ]["engine_0/engine.plan"]["sha256"],
            "clip_checkpoint": settings["person_appearance_features"]["models"][
                "encoder"
            ]["assets"]["checkpoint"]["sha256"],
            "clip_engine_manifest": dual_sha256(args.clip_engine / "engine.json"),
            "clip_engine_plan": settings["person_appearance_features"]["models"][
                "encoder"
            ]["assets"]["engine_0/engine.plan"]["sha256"],
            "aflink": settings["person_tracking"]["assets"]["aflink"]["sha256"],
        },
        "selection_settings": json_value(selection.cache_identity()),
    }
    write_json_atomic(args.output / "connection.json", receipt)
    print(
        f"connection_sha256={dual_sha256(args.output / 'connection.json')}", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "archive", "sequence"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--clip", choices=("028", "004"), default="028")
    parser.add_argument("--inputs-only", action="store_true")
    for name in ("vitpose-engine", "clip-engine", "output"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if not args.inputs_only:
        if any(
            value is None
            for value in (args.vitpose_engine, args.clip_engine, args.output)
        ):
            parser.error(
                "Inference requires --vitpose-engine, --clip-engine and --output"
            )
        if not os.environ.get("TENNIS_RUN_ID") or not os.environ.get("TENNIS_GPU_SLOT"):
            parser.error("Feature inference requires a training-queue allocation")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    run(args)


if __name__ == "__main__":
    main()
