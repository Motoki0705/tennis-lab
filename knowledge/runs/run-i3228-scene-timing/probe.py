"""Time a triangulation Jacobian change and check reused model asset bindings."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from run import (
    CONDITION,
    REPO,
    artifact,
    bind_saved_engine,
    cpu_only,
    head,
    no_cuda,
    runtime,
    snapshot,
    source_of,
    timed,
)
from scale import hashes
from scipy.optimize import least_squares

from src.tasks.person_tracking.court_linking import LinkingConfig
from src.tasks.player_association.appearance.sampling import CropSamplingConfig
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.people.identity import PlayerIdentitiesOutput
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingOutput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionInput,
    PlayerSelectionModule,
)
from src.tennis_scene.pipeline.components.people.triangulation import (
    PlayerTriangulationModule,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext
from src.tennis_scene.pipeline.input_assembly.reconstruction import (
    PlayerTriangulationInputAssembler,
)
from src.tennis_scene.pipeline.observation_types import ObjectObservations
from src.tennis_scene.pipeline.runtime.inference_runtime import InferenceRuntime
from src.tennis_scene.pipeline.runtime.model_resources import appearance_model
from src.tennis_scene.pipeline.runtime.tensorrt_assets import TensorRTModel
from src.utils.geometry import triangulation as geometry
from src.utils.io import write_json_atomic

CLIP = "video_000/clip_027"


def project_jacobian(point, projections, _target, scale):
    """Derivative of the original weighted reprojection residual."""
    linear = projections[:, :, :3]
    projected = linear @ point + projections[:, :, 3]
    normal = np.abs(projected[:, 2]) > 1e-9
    inverse_depth = 1 / np.where(normal, projected[:, 2], 1e-9)
    delta = linear[:, :2] * inverse_depth[:, None, None]
    denominator_grad = (projected[:, :2] * (normal * inverse_depth**2)[:, None])[
        :, :, None
    ] * linear[:, 2:3]
    return ((delta - denominator_grad) * scale[:, :, None]).reshape(-1, 3)


def triangulation_trial_inputs(cfg, store, source):
    module = PlayerTriangulationModule(
        source.camera_ids,
        reprojection_px=cfg.player_reprojection_px,
        joint_confidence=cfg.joint_confidence,
    )
    sources = {
        "alignment": ("camera_alignment", CameraAlignmentOutput),
        "calibration": ("court_calibration", CourtCalibrationOutput),
        "identities": ("player_association", PlayerIdentitiesOutput),
        **{
            f"pose_{cam}": (f"pose_estimation/{cam}", ObjectObservations)
            for cam in source.camera_ids
        },
    }
    inputs = {}
    for port, (name, value_type) in sources.items():
        spec = module.io.inputs[port]
        inputs[port] = artifact(store, name, spec.schema, spec.version, value_type)
    frames = slice(80, 96)
    grouped = PlayerTriangulationInputAssembler(cfg.human_vis_threshold).assemble(
        AssemblyContext(source),
        inputs,
    )
    selected = replace(
        grouped.observations,
        **{
            key: getattr(grouped.observations, key)[:, :, frames]
            for key in ("uv_px", "confidence", "visibility", "raw_indices")
        },
    )
    return (
        module,
        replace(grouped, observations=selected),
        frames,
        {name: store.references[name]["artifact_id"] for name, _ in sources.values()},
    )


def triangulation(cfg, store, source) -> dict[str, Any]:
    module, inputs, frames, refs = triangulation_trial_inputs(cfg, store, source)
    outputs, trials = {}, {}
    for label in ("finite_diff_1", "analytic_1", "analytic_2", "finite_diff_2"):
        counts = {"problems": 0, "residual_calls": 0}

        jacobian = project_jacobian if label.startswith("analytic") else "2-point"

        def fit(residual, x0, *, counts=counts, jac=jacobian, **kwargs):
            def observed(x, *args):
                counts["residual_calls"] += 1
                return residual(x, *args)

            counts["problems"] += 1
            return least_squares(observed, x0, jac=jac, **kwargs)

        with patch.object(geometry, "least_squares", fit):
            result = timed(trials, label, module.process, inputs).skeleton
        if result is None:
            raise ValueError("No skeleton in triangulation comparison")
        outputs[label] = result
        trials[label].update(counts)
    baseline, candidate = outputs["finite_diff_1"], outputs["analytic_1"]
    if any(
        hashes(outputs[first]) != hashes(outputs[second])
        for first, second in (
            ("finite_diff_1", "finite_diff_2"),
            ("analytic_1", "analytic_2"),
        )
    ):
        raise ValueError("Repeated methods did not preserve array bytes")
    mask = baseline.valid & candidate.valid
    if not mask.any():
        raise ValueError("No commonly valid points in the Jacobian trial")
    differences = {
        name: int(np.count_nonzero(getattr(baseline, name) != getattr(candidate, name)))
        for name in ("valid", "reasons", "inliers", "positions", "reprojection_px")
    }
    return {
        "frames": [frames.start, frames.stop],
        "input_artifact_ids": refs,
        "measurements": trials,
        "changed_values": differences,
        "valid_points_in_both": int(mask.sum()),
        "max_position_delta_m": float(
            np.linalg.norm(
                (baseline.positions - candidate.positions)[mask], axis=1
            ).max()
        ),
        "max_reprojection_delta_px": float(
            np.abs(baseline.reprojection_px - candidate.reprojection_px).max()
        ),
        "median_thread_cpu_s": {
            method: median(
                row["thread_cpu_s"] for k, row in trials.items() if k.startswith(method)
            )
            for method in ("finite_diff", "analytic")
        },
    }


def selection(cfg, store, source) -> dict[str, Any]:
    appearance = cfg.player_association.appearance
    if appearance is None or cfg.association_encoder_weights is None:
        raise ValueError(
            "Selection check requires the archived CLIP appearance declaration"
        )
    with patch.object(TensorRTModel, "bind", bind_saved_engine):
        encoder = appearance_model(
            appearance.encoder,
            cfg.association_encoder_weights,
            cfg.device,
            no_cuda,
            clip=cfg.people.runtime.clip_reid,
        )
    component = PlayerSelectionModule(
        LinkingConfig(max_candidates=cfg.max_tracks_per_camera),
        footpoints=cfg.player_association.footpoints,
        sampling=CropSamplingConfig(),
        encoder=encoder,
        encoder_name=appearance.encoder,
        device=cfg.device,
        enabled=True,
    )
    video = source.videos[0]
    calibration = artifact(
        store, "court_calibration", "local_court_calibration", 1, CourtCalibrationOutput
    )
    name = f"person_tracking/{video.camera_id}"
    tracks = artifact(store, name, "person_tracks", 7, PersonTrackingOutput)
    inputs = PlayerSelectionInput(video, calibration, tracks)
    trials: dict[str, Any] = {}
    outputs = {}
    keys = [(source.clip_id, label) for label in ("first", "reused")]
    with InferenceRuntime({key: component.model_specs() for key in keys}) as inference:
        for key in keys:
            with inference.node(key) as models:
                outputs[key[1]] = timed(
                    trials, key[1], component.process_with_models, inputs, models
                )
    if hashes(outputs["first"]) != hashes(outputs["reused"]):
        raise ValueError("Model asset reuse changed output arrays")
    return {
        "camera_id": video.camera_id,
        "input_artifact_id": store.references[name]["artifact_id"],
        "measurements": trials,
        "arrays_equal": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2363", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("mode", choices=("triangulation", "selection"))
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((REPO / "outputs").resolve()):
        parser.error("Use a scratch path under worktree outputs")
    with cpu_only():
        revision = head()
        cfg, _ = runtime(args.i2363, args.output.parent)
        store, _ = snapshot(args.i2363, CLIP)
        workload = selection if args.mode == "selection" else triangulation
        result = workload(cfg, store, source_of(store))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            args.output,
            {
                "checkout_head": revision,
                "main_commit": CONDITION["main_commit"],
                "cuda_initialized": torch.cuda.is_initialized(),
                "cuda_visible_devices": "",
                "clip_id": CLIP,
                "threads": CONDITION["threads"],
                "cpu_load": os.getloadavg(),
                **result,
            },
        )
        print(f"{args.mode} comparison complete")


if __name__ == "__main__":
    main()
