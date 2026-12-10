"""Replay the prepared cameras and selected-player inputs from saved artifacts on CPU."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from subprocess import check_output
from time import monotonic

import numpy as np
from omegaconf import OmegaConf

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline.__main__ import pipeline_config
from src.tennis_scene.match_pipeline.geometry import prepare_geometry
from src.tennis_scene.match_pipeline.reconstruction import tracked_scene_inputs, triangulate
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    PinnedBallCourt,
    read_prepared_geometry,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.pipeline.video_court.diagnostics import clip_report
from src.tennis_scene.pipeline.video_court.policy import apply_drift_policy
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import write_json_atomic


CLIPS = ("clip_000", "clip_001", "clip_002")
OBSERVATION_NODES = {
    "court_detection", "court_calibration", "person_detection", "person_pose_features",
    "person_appearance_features", "ball_detection", "ball_points", "multiview_pose",
    "multiview_tracking",
}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src.resolve(strict=True), dst)


def snapshot_clip(source: MatchLayout, destination: MatchLayout, name: str) -> None:
    root, out = source.clip_scene_dir(name), destination.clip_scene_dir(name)
    saved = StoreReader(root / "scene.json")
    refs = {
        key: value for key, value in saved.references.items()
        if key.split("/", 1)[0] in OBSERVATION_NODES
    }
    for record in refs.values():
        folder = (root / record["path"]).parent
        for path in folder.iterdir():
            if path.is_file():
                link(path, out / path.relative_to(root))
    write_json_atomic(out / "scene.json", {**saved.document, "artifacts": refs, "exports": {}})
    link(source.clip_json(name), destination.clip_json(name))
    for camera in saved.camera_ids:
        link(source.clip_video(name, camera), destination.clip_video(name, camera))


def shape(root: Path) -> dict:
    counts: Counter = Counter()
    files: Counter = Counter()
    sizes: Counter = Counter()
    for component in (root / "components").iterdir():
        for generation in component.iterdir():
            if not (generation / f"{component.name}.json").is_file():
                continue
            counts[component.name] += 1
            for path in generation.iterdir():
                if path.is_file():
                    files[component.name] += 1
                    sizes[component.name] += path.stat().st_size
    return {
        key: {"generations": counts[key], "files": files[key], "bytes": sizes[key]}
        for key in sorted(counts)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("failed_workspace", type=Path)
    parser.add_argument("published_match", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-generated", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the empty string for this replay")
    started = monotonic()
    source = MatchLayout((args.failed_workspace / "working/match_001").resolve())
    original = MatchLayout(args.published_match.resolve())
    out = args.output.resolve()
    if any(out.is_relative_to(root) or root.is_relative_to(out) for root in (source.root, original.root)):
        raise ValueError("Diagnostic output must be separate from the original inputs")
    out.mkdir(parents=True)
    sandbox = MatchLayout(out / "match_001")
    manifest_sha = dual_sha256(original.manifest_json)
    progress = args.failed_workspace / "progress.json"
    progress_sha = dual_sha256(progress)
    side = json.loads(progress.read_bytes())["stages"]["court_side"]["details"]["side"]
    pinned = PinnedBallCourt.load(
        source.court_side_store, side, source.court_store, source.court_drift_store
    )
    link(source.match_json, sandbox.match_json)
    for name in CLIPS:
        snapshot_clip(source, sandbox, name)
    head = check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    runtime = MultiviewSceneConfig.from_batch_yaml(
        OmegaConf.to_yaml(pipeline_config(out, out / "working"), resolve=True)
    )
    report = {"checkout": head, "saved_progress_sha256": progress_sha,
              "original_manifest_sha256": manifest_sha, "clips": {}}
    for clip in prepare_video_inputs(sandbox.root):
        key, name = clip.media.source.clip_id, clip.inputs.record.clip_name
        clip_start = monotonic()
        receipt = prepare_geometry(clip, pinned, head)
        geometry = read_prepared_geometry(clip, ArtifactRef(**receipt.details["geometry"]))
        old = StoreReader(source.clip_scene_dir(name) / "scene.json")
        differences = None
        if name in CLIPS[:2]:
            previous, _ = old.payload("camera_alignment")
            differences = {}
            for current, prior in zip(geometry.alignment.cameras, previous["geometry"]["cameras"], strict=True):
                earlier = PinholeCamera(**prior)
                assert current.camera_id == earlier.camera_id
                np.testing.assert_allclose(current.matrix, earlier.matrix, atol=1e-7, rtol=1e-7)
                differences[current.camera_id] = float(np.max(np.abs(current.matrix - earlier.matrix)))
        prepared_seconds = monotonic() - clip_start

        # Use saved pixels only when all media hashes match. This copies neither
        # event/point review nor a human decision into the diagnostic generation.
        previous = StoreReader(original.clip_scene_dir(name) / "scene.json")
        media = {video["camera_id"]: video["sha256"] for video in previous.source["videos"]}
        assert dict(clip.inputs.media_sha256) == media
        prior_positions = original.ball_positions_json(name)
        annotation = json.loads(prior_positions.read_bytes())
        annotation["metadata"] = {"camera_geometry_sha256": geometry.reference.sha256}
        positions = sandbox.ball_positions_json(name)
        write_json_atomic(positions, annotation)
        ball = triangulate(sandbox, clip, geometry, head)
        current = StoreReader(clip.inputs.scene_dir / "scene.json")
        _, frozen = tracked_scene_inputs(clip, current, geometry, dual_sha256(positions), runtime, 2)
        tracks = read_tracks(current.root)
        ids = tracks.selection.selected_track_ids
        assert len(ids) == 4
        skeleton = frozen.people.skeleton
        residual = skeleton.reprojection_px[skeleton.inliers]
        drift = {
            camera: apply_drift_policy(
                clip_report(pinned.court, camera, key), "warn",
                common_status=pinned.court.cameras[camera]["status"],
            )["status"]
            for camera in current.camera_ids
        }
        report["clips"][name] = {
            "frames": clip.media.source.num_frames,
            "prepared_seconds": prepared_seconds,
            "seconds": monotonic() - clip_start,
            "media_sha256": media,
            "camera_sides": geometry.camera_sides,
            "half_turns": list(geometry.alignment.view_half_turns),
            "matrix_max_absolute_difference": differences,
            "court_reprojection_rmse_px": receipt.details["court_reprojection_rmse_px"],
            "shared_court_camera_status": {c: pinned.court.cameras[c]["status"] for c in current.camera_ids},
            "court_side_verdict": receipt.details["court_side_verdict"],
            "court_drift": drift,
            "selected_ids": list(ids),
            "selected_court_frames": [tracks.selection.decisions[i].court_frames for i in ids],
            "selected_reprojection_px": {
                "observations": int(residual.size),
                "p50": float(np.quantile(residual, 0.50)),
                "p95": float(np.quantile(residual, 0.95)),
                "max": float(residual.max()),
            },
            "ball": ball.details,
            "original_positions_sha256": dual_sha256(prior_positions),
            "bound_positions_sha256": dual_sha256(positions),
        }
        # These shapes count physical saved generations at their respective stages.
        # GPU body reconstruction has not been run in this CPU replay.
        report["clips"][name]["component_sizes"] = {
            "old_match_publication": shape(previous.root),
            "fixed_geometry_and_ball_before_body": shape(current.root),
        }
        if args.previous_generated is not None and name in CLIPS[:2]:
            before = MatchLayout(args.previous_generated.resolve())
            report["clips"][name]["component_sizes"]["previous_entry_publication"] = shape(before.clip_scene_dir(name))
        print(json.dumps({k: v for k, v in report["clips"][name].items() if k != "component_sizes"}, sort_keys=True), flush=True)
    assert dual_sha256(original.manifest_json) == manifest_sha
    assert dual_sha256(progress) == progress_sha
    report["seconds"] = monotonic() - started
    write_json_atomic(out / "report.json", report)


if __name__ == "__main__":
    main()
