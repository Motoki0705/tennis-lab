"""Recompute the current body and Scene recipe from the fixed v5 ball/cameras."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from benchmark import (
    DIAGNOSIS,
    Clip,
    file_sha256,
    input_options,
    inputs_from_args,
    read_json,
    read_pinned,
    require_sha256,
    write_json,
)

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import FrozenInputs, assemble_players
from src.tennis_scene.multiview_scene.recipe import (
    adapter_settings,
    make_clip_execution,
    prepare_store,
)
from src.tennis_scene.multiview_scene.report import report_clip
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.pipeline.runtime.execution_plan import ExecutionPlan
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_recording import InferenceRecorder

RECOMPUTED = (
    "body_view_selection",
    "hmr2_features",
    "gvhmr",
    "body_placement",
    "scene_assembly",
)
FIXED_BALL = ("ball_uv", "ball_vis", "ball_3d", "ball_3d_valid", "ball_rejection_code")


def verify_published_case(
    clip: Clip,
    result: dict[str, Any],
    track_receipt: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    archive = Path(result["scene_path"]).resolve()
    if not archive.is_relative_to(output.resolve()):
        raise ValueError("Body result points outside its isolated store")
    require_sha256(archive, result["scene_sha256"])
    scene = load_scene_result(archive)
    if (scene.num_frames, scene.fps) != (clip.source.num_frames, clip.source.fps):
        raise ValueError("Body result altered the fixed source timeline")
    reader = StoreReader(output / "scene.json")
    if (
        reader.references != result["artifact_refs"]
        or reader.source_sha256 != clip.source_key
    ):
        raise ValueError("Body result provenance changed after writing the receipt")
    frozen = reader.descriptor("multiview_scene_inputs")
    expected = {**clip.pins, "tracking": track_receipt}
    if result["pins"] != expected or frozen["identity"]["pins"] != expected:
        raise ValueError("Body result uses a different tracking or v5 artifact")
    for name in RECOMPUTED:
        if result["timing"][name]["status"] != "executed" or reader.stale_dependencies(
            name
        ):
            raise ValueError(f"Body stage was loaded from a stale artifact: {name}")
        reader.payload(name)
    inference_file = output / "inference.json"
    inference = read_json(inference_file)
    if (
        inference["status"] != "complete"
        or inference["metadata"]["clip_id"] != clip.source.clip_id
    ):
        raise ValueError("Inference recording did not complete for the requested clip")
    v5 = clip.videos[0].parents[1] / "scene" / "scene.json"
    require_sha256(v5, result["v5_index_sha256"])
    ref = read_json(v5)["exports"]["scene"]["files"]["scene"]
    with np.load(v5.parent / ref["path"], allow_pickle=False) as baseline:
        if any(
            not np.array_equal(getattr(scene, key), baseline[key]) for key in FIXED_BALL
        ):
            raise ValueError("Recomputed body changed the fixed v5 ball results")
    reader.assert_unchanged()
    return {
        "scene_sha256": result["scene_sha256"],
        "inference_sha256": file_sha256(inference_file),
        "queue_job": inference["metadata"]["queue_job"],
        "inference_status": inference["status"],
        "wall_seconds": inference["total_wall_seconds"],
        "recomputed": RECOMPUTED,
    }


def run_case(
    clip: Clip,
    input_receipt: dict[str, Any],
    track_root: Path,
    output: Path,
    config: MultiviewSceneConfig,
    implementation: str,
    *,
    prepare_only: bool,
) -> dict[str, Any]:
    if output.exists():
        raise ValueError(f"Body comparison requires a fresh output store: {output}")
    index_path = clip.videos[0].parents[1] / "scene" / "scene.json"
    index = read_json(index_path)
    ref = index["artifacts"]["multiview_scene_inputs"]
    saved = read_pinned(index_path.parent, ref, clip.source_key, FrozenInputs)
    if saved.pins != clip.pins:
        raise ValueError("Frozen v5 Scene inputs disagree with descriptor provenance")
    for fixed, recorded in zip(clip.videos, clip.source.videos, strict=True):
        if not fixed.samefile(recorded.path):
            require_sha256(recorded.path, recorded.sha256)
    tracks = read_tracks(track_root, expected_artifact_id=input_receipt["artifact_id"])
    track_reader = StoreReader(track_root / "scene.json")
    if (
        track_reader.source_sha256 != clip.source_key
        or track_reader.references["multiview_tracking"] != input_receipt
    ):
        raise ValueError("Body comparison would use a different tracking artifact")
    track_desc = track_reader.descriptor("multiview_tracking")
    if track_desc["provenance"]["frame_pose_candidates"] != saved.pins["candidates"]:
        raise ValueError("Body comparison would change the original 3D candidates")
    candidates = clip.candidates()
    detections, poses = zip(*clip.observations(candidates), strict=True)
    people = assemble_players(
        clip.source,
        tracks,
        candidates,
        detections,
        poses,
        players_per_side=2,
        threshold=config.human_vis_threshold,
        crops=config.crops,
    )
    imported = replace(
        saved, people=people, pins={**saved.pins, "tracking": input_receipt}
    )
    prepared = prepare_store(
        output,
        clip.source,
        imported,
        index_path,
        adapter_settings(config, implementation),
    )
    execution = make_clip_execution(
        prepared, config, implementation, prepare_only=prepare_only
    )
    plan = ExecutionPlan([execution])
    executor = PlanExecutor(plan)
    if not prepare_only:
        with InferenceRecorder(
            output / "inference.json",
            metadata={
                "clip_id": clip.source.clip_id,
                "queue_job": os.environ["TENNIS_RUN_ID"],
            },
            devices=("cuda:0",),
        ):
            executor.run()
    else:
        executor.run()
    timing = {
        node: {"seconds": sec, "status": plan.statuses[(clip.source.clip_id, node)]}
        for (_, node), sec in plan.seconds.items()
    }
    result: dict[str, Any] = {
        "timing": timing,
        "pins": imported.pins,
        "v5_index_sha256": file_sha256(index_path),
    }
    if prepare_only:
        return result
    if any(timing[node]["status"] != "executed" for node in RECOMPUTED):
        raise ValueError("A body-dependent stage unexpectedly loaded a cached artifact")
    scene, scene_path = executor.finalize_clip(clip.source.clip_id)
    if not isinstance(scene, SceneResult):
        raise TypeError("Current reconstruction did not produce a typed SceneResult")
    source_export = index["exports"]["scene"]["files"]["scene"]
    with np.load(index_path.parent / source_export["path"], allow_pickle=False) as old:
        for key in FIXED_BALL:
            if not np.array_equal(getattr(scene, key), old[key]):
                raise ValueError(f"Body comparison changed fixed v5 ball field {key}")
    report = report_clip(
        StoreReader(output / "scene.json"), players_per_side=2, new=True
    )
    observed, quality, heading, mesh = (
        scene.player_observed,
        scene.player_valid,
        scene.player_heading_valid,
        scene.player_smpl_valid,
    )
    if (
        observed is None
        or quality is None
        or heading is None
        or mesh is None
        or scene.player_rejection_code is None
    ):
        raise ValueError(
            "Recomputed scene has no explicit observed/root/heading/mesh masks"
        )
    if not np.array_equal(observed, people.skeleton.valid.any(axis=-1)):
        raise ValueError("Scene counted a non-measured observation")
    unique, counts = np.unique(scene.player_rejection_code, return_counts=True)
    paired = quality[:, 1:] & quality[:, :-1]
    steps = np.linalg.norm(np.diff(scene.player_position, axis=1), axis=-1)[paired]
    scene_hash = file_sha256(scene_path)
    result.update(
        {
            "scene_path": str(scene_path),
            "scene_sha256": scene_hash,
            "report": report,
            "mask_counts": {
                "observed": int(observed.sum()),
                "root_valid": int(quality.sum()),
                "heading_valid": int(heading.sum()),
                "mesh_valid": int(mesh.sum()),
                "observed_without_root": int((observed & ~quality).sum()),
                "root_without_heading": int((quality & ~heading).sum()),
                "heading_without_mesh": int((heading & ~mesh).sum()),
            },
            "root_rejection_codes": dict(
                zip(unique.astype(str).tolist(), counts.tolist(), strict=True)
            ),
            "root_steps_m": {
                "pairs": len(steps),
                "p95": float(np.quantile(steps, 0.95)) if len(steps) else None,
                "max": float(steps.max()) if len(steps) else None,
            },
            "artifact_refs": StoreReader(output / "scene.json").references,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--ablation-report", type=Path)
    parser.add_argument("--clip", action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    if not (args.prepare_only or args.verify_existing) and not (
        os.environ.get("TENNIS_RUN_ID") and os.environ.get("TENNIS_GPU_RESOURCE")
    ):
        parser.error("Run body recomputation through the shared GPU queue")
    receipt = (
        read_json(args.ablation_report)["clips"]
        if args.ablation_report is not None
        else read_json(args.replay / "replay.json")
    )
    clips = inputs_from_args(args).clips(names=tuple(args.clip or DIAGNOSIS))
    if args.verify_existing:
        receipt_file = args.output / "downstream.json"
        results = read_json(receipt_file)
        require_sha256(args.progress, results["progress_sha256"])
        verified = {
            clip.name: {
                name: verify_published_case(
                    clip,
                    record,
                    receipt[clip.name][name]["tracks"],
                    args.output / name / clip.source.clip_id,
                )
                for name, record in results["clips"][clip.name].items()
            }
            for clip in clips
        }
        write_json(
            args.output / "verified.json",
            {"downstream_receipt_sha256": file_sha256(receipt_file), "clips": verified},
        )
        print(verified, flush=True)
        return
    config = MultiviewSceneConfig.from_batch_yaml(
        read_json(args.progress)["pipeline_config_yaml"]
    )
    implementation = document_digest(source_digests(Path("src").resolve()))
    results = {}
    for clip in clips:
        variants = {}
        for variant in ("T0", "T2"):
            variants[variant] = run_case(
                clip,
                receipt[clip.name][variant]["tracks"],
                args.replay / variant / clip.source.clip_id,
                args.output / variant / clip.source.clip_id,
                config,
                implementation,
                prepare_only=args.prepare_only,
            )
            print(
                clip.name,
                variant,
                variants[variant].get("report", variants[variant].get("timing")),
                flush=True,
            )
        results[clip.name] = variants
    write_json(
        args.output / "downstream.json",
        {
            "progress_sha256": file_sha256(args.progress),
            "implementation": implementation,
            "clips": results,
        },
    )


if __name__ == "__main__":
    main()
