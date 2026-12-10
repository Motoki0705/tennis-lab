"""Compare raw camera trackers from the saved detector/pose/appearance tensors."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from replay_saved import store
from trace_tracks import reselect

from src.tasks.person_tracking.contracts import DetectionFeatures
from src.tasks.person_tracking.sequence import TrackingConfig, track_sequence
from src.tasks.person_tracking.strongsort_offline import AFLink
from src.tennis_scene.multiview_scene.inputs import read_payload
from src.tennis_scene.pipeline.components.people.person_detection import PersonDetectionOutput
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.components.people.person_tracking import PersonTrackingOutput
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source


def tracker(scene, camera, settings, aflink):
    video = read_scene_source(scene.root, scene.source).video(camera)
    detections = read_payload(scene, f"person_detection/{camera}", "person_detections", 2, PersonDetectionOutput)
    poses = read_payload(scene, f"person_pose_features/{camera}", "person_pose_features", 2, PersonPoseFeaturesOutput)
    appearance = read_payload(scene, f"person_appearance_features/{camera}", "person_appearance_features", 4, PersonAppearanceFeaturesOutput)
    rows = require_alignment(video, detections, poses, appearance)

    def frames():
        for frame in range(video.num_frames):
            start, end = detections.frame_offsets[frame : frame + 2]
            yield DetectionFeatures(
                frame, rows[start:end], detections.boxes_xyxy[start:end],
                detections.confidence[start:end], poses.keypoints[start:end],
                appearance.embeddings[start:end], appearance.appearance_valid[start:end],
            )

    result = track_sequence(frames(), fps=video.fps, config=settings, aflink=aflink)
    return PersonTrackingOutput(
        camera, result.track_ids, result.boxes, result.observed, result.source_track_ids, (),
        replace(result.evidence, encoder_identity=appearance.encoder_identity),
        result.reconstruction, result.link_candidates,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    old_scene, new_scene = store(args.old, "clip_002"), store(args.new, "clip_002")
    aflink = AFLink(Path("ckpt/person_tracking/AFLink_epoch20.pth"))
    settings = TrackingConfig()
    assert new_scene.descriptor("person_tracking/cam0")["identity"]["settings"]["profile"] == settings.identity()
    if args.control:
        now = monotonic()
        control = tracker(new_scene, "cam0", settings, aflink)
        expected = read_payload(new_scene, "person_tracking/cam0", "person_tracks", 7, PersonTrackingOutput)
        data = {
            "track_ids_equal": np.array_equal(control.track_ids, expected.track_ids),
            "boxes_equal": np.array_equal(control.boxes_xyxy, expected.boxes_xyxy),
            "source_rows_equal": np.array_equal(control.evidence.detection_rows, expected.evidence.detection_rows),
            "seconds": round(monotonic() - now, 3),
        }
        args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        return
    baseline = {}
    data = {"raw_tracks": {}}
    for camera in new_scene.camera_ids:
        now = monotonic()
        baseline[camera] = tracker(old_scene, camera, settings, aflink)
        stored = read_payload(new_scene, f"person_tracking/{camera}", "person_tracks", 7, PersonTrackingOutput)
        data["raw_tracks"][camera] = {
            "old_input_replay_track_count": len(baseline[camera].track_ids),
            "new_input_saved_track_count": len(stored.track_ids),
            "old_input_replay_observations": int(baseline[camera].observed.sum()),
            "new_input_saved_observations": int(stored.observed.sum()),
            "old_input_replay_seconds": round(monotonic() - now, 3),
        }
        print(camera, data["raw_tracks"][camera], flush=True)
    data["old_detection_pose_appearance_old_calibration"] = reselect(new_scene, old_scene, baseline)
    data["old_detection_pose_appearance_new_calibration"] = reselect(new_scene, new_scene, baseline)
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
