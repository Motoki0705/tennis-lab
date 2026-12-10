"""Replay the association decision with saved selected tracks and embeddings."""
import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

from src.tasks.player_association.appearance.sampling import (
    CropSamplingConfig,
    TrackAppearance,
    sample_tracks,
)
from src.tasks.player_association.association.associate import (
    AssociationUndecided,
    CameraTracks,
    associate,
)
from src.tasks.player_association.association.config import load_association_config
from src.tasks.player_association.geometry.footpoints import ground_footpoints
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.geometry.triangulation import PinholeCamera


def store(match: Path, clip: str) -> StoreReader:
    return StoreReader(match / "clips" / clip / "scene/scene.json")


def camera_data(scene: StoreReader):
    body, _ = scene.payload("court_calibration")
    side = scene.descriptor("multiview_pose")["provenance"]["court_side"]
    views = body["calibration"]["views"]
    cameras = tuple(
        PinholeCamera(**view["camera"]).half_turned(turn)
        for view, turn in zip(views, side["view_half_turns"], strict=True)
    )
    assert tuple(camera.camera_id for camera in cameras) == scene.camera_ids
    return dict(zip(scene.camera_ids, cameras, strict=True)), {
        "local_calibration": scene.references["court_calibration"]["artifact_id"],
        "shared_court": side["court_digest"],
        "shared_drift": side["drift_digest"],
        "side_turns": side["view_half_turns"],
        "fit_rmse_px": {camera.camera_id: view["rmse_px"] for camera, view in zip(cameras, views)},
    }


def selected(scene: StoreReader):
    selected_tracks, appearances = {}, {}
    for camera in scene.camera_ids:
        artifact, _ = scene.payload(f"player_selection/{camera}")
        track = artifact["tracks"]
        detection, _ = scene.payload(f"person_detection/{camera}")
        samples = sample_tracks(
            track["boxes_xyxy"], track["observed"], scene.size, CropSamplingConfig()
        )
        evidence = track["evidence"]
        assert evidence["encoder"] == "clipreid_vitb16_market1501"
        feature, _ = scene.payload(f"person_appearance_features/{camera}")
        output = []
        for row, sample in enumerate(samples):
            for frame in sample.frames:
                start, end = detection["frame_offsets"][frame : frame + 2]
                raw = evidence["detection_rows"][row, frame]
                relative = np.flatnonzero(detection["source_rows"][start:end] == raw)
                assert len(relative) == 1, (camera, row, frame, raw)
                index = start + relative[0]
                assert np.array_equal(detection["boxes_xyxy"][index], track["boxes_xyxy"][row, frame])
                assert np.array_equal(feature["embeddings"][index], evidence["embeddings"][row, frame])
                assert feature["appearance_valid"][index] and evidence["appearance_valid"][row, frame]
            output.append(TrackAppearance(sample.frames, evidence["embeddings"][row, sample.frames]))
        selected_tracks[camera] = track
        appearances[camera] = tuple(output)
    return selected_tracks, appearances


def paired_tracks(scene, cameras, track, appearance):
    return [
        CameraTracks(
            cameras[camera],
            scene.size,
            track[camera]["track_ids"],
            track[camera]["boxes_xyxy"],
            track[camera]["observed"],
            appearance[camera],
        )
        for camera in scene.camera_ids
    ]


def run_association(cameras, fps, config):
    start = monotonic()
    try:
        result = associate(cameras, fps, config)
    except AssociationUndecided as error:
        return {"status": error.reason, "message": str(error),
                "seconds": round(monotonic() - start, 3), "diagnostics": error.diagnostics}
    return {"status": "complete", "seconds": round(monotonic() - start, 3),
            "diagnostics": result.diagnostics}


def calibration_difference(before, after, scene, tracks, config):
    points = np.array([
        [x, y, 0.] for x in (-5.485, 0., 5.485) for y in (-11.885, 0., 11.885)
    ])
    differences = {}
    for cam in scene.camera_ids:
        first = before[cam]
        second = after[cam]
        a_px, a_front = first.project(points)
        b_px, b_front = second.project(points)
        assert (a_front & b_front).all()
        px = np.linalg.norm(a_px - b_px, axis=-1)
        args = (tracks[cam]["boxes_xyxy"], tracks[cam]["observed"])
        a, va = ground_footpoints(*args, first, scene.size[1], config.footpoints)
        b, vb = ground_footpoints(*args, second, scene.size[1], config.footpoints)
        position = np.linalg.norm((a - b)[va & vb], axis=-1)
        differences[cam] = {
            "camera_center_displacement_m": float(np.linalg.norm(first.center - second.center)),
            "rotation_change_deg": float(np.degrees(np.arccos(np.clip(
                (np.trace(first.rotation @ second.rotation.T) - 1) / 2., -1., 1.
            )))),
            "court_grid_px_median": float(np.median(px)),
            "court_grid_px_max": float(np.max(px)),
            "valid_footpoints_before": int(va.sum()),
            "valid_footpoints_after": int(vb.sum()),
            "paired_footpoints": len(position),
            "footpoint_shift_m_median": float(np.median(position)),
            "footpoint_shift_m_p95": float(np.quantile(position, .95)),
        }
    return differences


def main():
    old, new, output = map(Path, sys.argv[1:])
    config = load_association_config(players_per_side=2)
    report = {"method": "saved per-detection CLIP-ReID embeddings on exact selected boxes"}
    for clip in ("clip_000", "clip_001", "clip_002"):
        scene = store(new, clip)
        cameras, meta = camera_data(scene)
        tracks, appearances = selected(scene)
        fps = scene.source["videos"][0]["fps"]
        same = run_association(paired_tracks(scene, cameras, tracks, appearances), fps, config)
        report[clip] = {
            "replay": same,
            "selected_track_counts": {k: len(t["track_ids"]) for k, t in tracks.items()},
            "appearance_samples": {k: sum(len(a.frames) for a in v) for k, v in appearances.items()},
        }
        if clip != "clip_002":
            saved, _ = scene.payload("player_association")
            d = saved["diagnostics"]["association"]
            same_d = same["diagnostics"]
            report[clip]["stored_match"] = {
                key: d[key] == same_d[key] for key in ("candidates", "identities", "selection")
            }
            continue
        reference_scene = store(old, clip)
        assert reference_scene.source_sha256 == scene.source_sha256
        old_cameras, old_meta = camera_data(reference_scene)
        assert old_meta["side_turns"] == meta["side_turns"]
        report["clip_002"]["calibrations"] = {"new": meta, "old": old_meta}
        report["clip_002"]["calibration_difference"] = calibration_difference(
            old_cameras, cameras, scene, tracks, config
        )
        old_case = run_association(
            paired_tracks(scene, old_cameras, tracks, appearances), fps, config
        )
        report["clip_002"]["old_calibration"] = old_case
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
