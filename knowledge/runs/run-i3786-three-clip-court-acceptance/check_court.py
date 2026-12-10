"""Exercise shared court and drift with the previous run's exported media."""

import json
import logging
import shutil
from pathlib import Path

from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline.__main__ import pipeline_config
from src.tennis_scene.match_pipeline.geometry import bind_court, build_court
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.video_court.diagnostics import clip_report
from src.tennis_scene.pipeline.video_court.policy import apply_drift_policy
from src.utils.checksum import dual_sha256


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    base = Path("outputs/issue-3786").resolve(strict=True)
    source = MatchLayout(base / "fixed/match_001")
    source_work = base / "fixed/.match_001-build"
    ledger = json.loads((source_work / "progress.json").read_bytes())
    if ledger["identity"]["code"][0] != "33522df18fed688e51cae4e6dd20cf3abc92b1ad":
        raise ValueError("Unexpected media and court seed producer")
    if ledger["stages"]["court_seeds"]["status"] != "complete":
        raise ValueError("Court seed stage must be complete")

    build_root = base / "court-stage-verified"
    build_root.mkdir()
    match = MatchLayout(build_root / source.match_id)
    workspace = build_root / f".{source.match_id}-build"
    court_dir = workspace / "court"
    court_dir.mkdir(parents=True)
    match.root.mkdir()
    shutil.copyfile(source.match_json, match.match_json)
    match_json_key = source.match_json.relative_to(source.root.parent).as_posix()
    if dual_sha256(match.match_json) != ledger["stages"]["match_inputs"]["files"][match_json_key]:
        raise ValueError("Match config copy disagrees with its receipt")
    for name in ledger["identity"]["clips"]:
        receipt = ledger["stages"][f"media/{name}"]
        if receipt["status"] != "complete":
            raise ValueError(f"Clip {name} has no completed media stage")
        for path_name, digest in receipt["files"].items():
            path = source.root.parent / path_name
            if not path.is_relative_to(source.clip_dir(name)):
                continue
            target = match.clip_dir(name) / path.relative_to(source.clip_dir(name))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if dual_sha256(target) != digest:
                raise ValueError(f"Media copy disagrees with {name} receipt")
    for path_name, digest in ledger["stages"]["court_seeds"]["files"].items():
        path = source.root.parent / path_name
        target = court_dir / path.name
        shutil.copyfile(path, target)
        if dual_sha256(target) != digest:
            raise ValueError(f"Court candidate copy disagrees with the {path.name} receipt")

    clips = prepare_video_inputs(match.root)
    runtime = PipelineRuntimeConfig.from_config(
        pipeline_config(build_root, workspace, 2), bind_inputs=False
    )
    code = TennisSceneOrchestrator(runtime).code_identity
    try:
        stage = build_court(match, clips, runtime, court_dir, code)
    except ValueError as error:
        print(json.dumps({"status": "failed", "reason": str(error)}), flush=True)
        raise
    court, _ = bind_court(match, runtime, stage.details)
    reports = {}
    for clip in clips:
        court.bind(clip.media.source)
        clip_id = clip.media.source.clip_id
        reports[clip_id] = {}
        for camera_id, camera in court.cameras.items():
            measured = clip_report(court, camera_id, clip_id)
            admitted = apply_drift_policy(measured, runtime.video_court_unobservable_policy, common_status=camera["status"])
            reports[clip_id][camera_id] = {
                "common": camera["status"],
                "measurement": measured["status"],
                "status": admitted["status"],
                "reason": admitted["reason"],
                "frames": [frame["frame_index"] for frame in admitted["frames"]],
                "max_measured_displacement_px": max(
                    (frame["max_displacement_px"] for frame in admitted["frames"]
                     if frame.get("max_displacement_px") is not None),
                    default=None,
                ),
            }
    print(
        json.dumps(
            {
                "status": "passed",
                "implementation": code,
                "clips": [clip.media.source.clip_id for clip in clips],
                "candidate_manifests": len(court.cameras),
                "per_clip_camera": reports,
                "court_digest": stage.details["court"],
                "drift_digest": stage.details["drift"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
