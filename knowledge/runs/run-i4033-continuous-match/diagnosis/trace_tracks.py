"""Trace association segments back to detections and selected multiview players."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from replay_saved import camera_data, paired_tracks, run_association, store

from src.tasks.person_tracking.court_linking import LinkingConfig, select_linked_candidates
from src.tasks.person_tracking.feature_tracks import evidence_appearance
from src.tasks.person_tracking.linked_timeline import linked_timeline
from src.tasks.player_association.appearance.sampling import (
    CropSamplingConfig,
    TrackAppearance,
    sample_tracks,
)
from src.tasks.player_association.association.associate import CameraTracks
from src.tasks.player_association.association.config import load_association_config
from src.tasks.player_association.geometry.footpoints import ground_footpoints
from src.tasks.player_association.geometry.region import in_play_region
from src.tennis_scene.multiview_scene.inputs import read_payload
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.pipeline.components.people.person_tracking import PersonTrackingOutput
from src.utils.geometry.bbox import pairwise_iou
from src.utils.geometry.triangulation import PinholeCamera


def detections(old, new):
    result = {}
    for camera in new.camera_ids:
        left, ld = old.payload(f"person_detection/{camera}")
        right, rd = new.payload(f"person_detection/{camera}")
        sizes = []
        equal = 0
        overlap = []
        for frame in range(new.frame_count):
            lo, hi = left["frame_offsets"][frame : frame + 2]
            i, j = right["frame_offsets"][frame : frame + 2]
            a, b = left["boxes_xyxy"][lo:hi], right["boxes_xyxy"][i:j]
            equal += int(np.array_equal(a, b))
            sizes.append((len(a), len(b)))
            if len(a) and len(b):
                iou = pairwise_iou(a, b)
                rows, cols = linear_sum_assignment(iou, maximize=True)
                overlap.extend(iou[rows, cols])
        overlap = np.array(overlap)
        changed = [key for key in ld["identity"]["settings"]
                   if ld["identity"]["settings"][key] != rd["identity"]["settings"][key]]
        runtime_diff = [key for key in ld["identity"]["settings"]["runtime"]
                        if ld["identity"]["settings"]["runtime"][key] != rd["identity"]["settings"]["runtime"][key]]
        result[camera] = {
            "total_boxes_before_after": np.asarray(sizes).sum(axis=0).tolist(),
            "frames_with_same_box_count": sum(a == b for a, b in sizes),
            "frames_with_identical_boxes": equal,
            "paired_boxes_iou_at_least_0_5": int((overlap >= .5).sum()),
            "paired_boxes_iou_at_least_0_9": int((overlap >= .9).sum()),
            "median_iou_of_pairs_at_least_0_5": float(np.median(overlap[overlap >= .5])),
            "setting_keys_changed": changed,
            "runtime_setting_keys_changed": runtime_diff,
        }
    return result


def mapping(scene):
    tracks = read_tracks(scene.root, expected_artifact_id=scene.references["multiview_tracking"]["artifact_id"])
    rows = tracks.observed & np.isin(tracks.track_ids, tracks.selection.selected_track_ids)
    frames = np.repeat(np.arange(scene.frame_count), np.diff(tracks.frame_offsets))
    out = {}
    for view, camera in enumerate(tracks.camera_ids):
        indices = np.flatnonzero(rows & (tracks.source_rows[:, view] >= 0))
        entries = {(int(frames[i]), int(tracks.source_rows[i, view])): int(tracks.track_ids[i])
                   for i in indices}
        assert len(entries) == len(indices)
        out[camera] = entries
    return out


def runs(mask):
    indices = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return indices.reshape(-1, 2).tolist()


def trace(scene, replay, config):
    pairs = mapping(scene)
    tracking = {cam: scene.payload(f"player_selection/{cam}")[0] for cam in scene.camera_ids}
    cameras, _ = camera_data(scene)
    d = replay["clip_002"]["replay"]["diagnostics"]
    report = {}
    for number in (1, 4):
        intervals = []
        all_feet = []
        for candidate in d["identities"][number]["candidates"]:
            segment = d["segments"][d["candidates"][candidate]]
            cam = segment["camera"]
            selected = tracking[cam]
            track = selected["tracks"]
            row = np.flatnonzero(track["track_ids"] == segment["track_id"]).item()
            foot, valid = ground_footpoints(
                track["boxes_xyxy"][row], track["observed"][row], cameras[cam],
                scene.size[1], config.footpoints
            )
            start, end = (segment[key] for key in ("start", "end"))
            valid[:start] = False
            valid[end:] = False
            seen = np.flatnonzero(valid)
            loc = foot[seen]
            source_rows = track["evidence"]["detection_rows"][row]
            identity = Counter(pairs[cam].get((int(frame), int(source_rows[frame])), -1)
                               for frame in seen)
            raw = Counter(map(int, selected["raw_track_ids"][selected["origin_rows"][row, seen]]))
            all_feet.append(np.where(valid[:, None], foot, np.nan))
            intervals.append({
                **segment,
                "candidate_index": candidate,
                "valid_span": [int(seen[0]), int(seen[-1] + 1)],
                "largest_valid_runs": sorted(runs(valid), key=lambda r: r[1] - r[0], reverse=True)[:5],
                "camera_raw_track_ids": raw,
                "selected_multiview_id_counts": identity,
                "footpoint_median_xy_m": np.median(loc, axis=0).tolist(),
                "footpoint_p05_xy_m": np.quantile(loc, .05, axis=0).tolist(),
                "footpoint_p95_xy_m": np.quantile(loc, .95, axis=0).tolist(),
            })
        points = np.stack(all_feet)
        seen = np.isfinite(points[..., 0]).any(axis=0)
        positions = np.nanmedian(points[:, seen], axis=0)
        inside = in_play_region(positions, config.region)
        assert int(inside.sum()) == d["identities"][number]["presence_frames"]
        report[number] = {
            "segments": intervals,
            "centroid_median_inside_xy_m": np.median(positions[inside], axis=0).tolist(),
            "centroid_median_all_seen_xy_m": np.median(positions, axis=0).tolist(),
            "centroid_p05_inside_xy_m": np.quantile(positions[inside], .05, axis=0).tolist(),
            "centroid_p95_inside_xy_m": np.quantile(positions[inside], .95, axis=0).tolist(),
        }
    return report


def reselect(scene, calibration, raw_by_camera=None):
    fps = scene.source["videos"][0]["fps"]
    views = calibration.payload("court_calibration")[0]["calibration"]["views"]
    local = {v["camera"]["camera_id"]: PinholeCamera(**v["camera"]) for v in views}
    config = load_association_config(players_per_side=2)
    sampling = CropSamplingConfig()
    tracks, appearance, equality, meta = {}, {}, {}, {}
    for cam in scene.camera_ids:
        raw = read_payload(
            scene, f"person_tracking/{cam}", "person_tracks", 7, PersonTrackingOutput
        ) if raw_by_camera is None else raw_by_camera[cam]
        saved, _ = scene.payload(f"player_selection/{cam}")
        assert saved["diagnostics"]["appearance"]["source"] == "tracked_detection_features"
        rules = LinkingConfig(**saved["diagnostics"]["rule"])
        original = CameraTracks(
            local[cam], scene.size, raw.track_ids, raw.boxes_xyxy, raw.observed,
            tuple(evidence_appearance(raw.boxes_xyxy, raw.observed, raw.evidence, scene.size, sampling))
        )
        _, diag = select_linked_candidates(original, fps, rules, config.footpoints)
        grouped, origins = linked_timeline(original, diag)
        equality[cam] = {
            "origin_rows": np.array_equal(origins, saved["origin_rows"]),
            "boxes": np.array_equal(grouped.boxes_xyxy, saved["tracks"]["boxes_xyxy"]),
            "observed": np.array_equal(grouped.observed, saved["tracks"]["observed"]),
        }
        meta[cam] = {"raw_tracks": len(raw.track_ids), "selected_groups": len(grouped.track_ids)}
        evidence = raw.evidence.regroup(origins)
        samples = sample_tracks(grouped.boxes_xyxy, grouped.observed, scene.size, sampling)
        versions = []
        for row, sample in enumerate(samples):
            assert evidence.appearance_valid[row, sample.frames].all()
            versions.append(TrackAppearance(sample.frames, evidence.embeddings[row, sample.frames]))
        tracks[cam] = {key: getattr(grouped, key) for key in ("track_ids", "observed", "boxes_xyxy")}
        appearance[cam] = tuple(versions)
    cams, _ = camera_data(calibration)
    result = run_association(paired_tracks(scene, cams, tracks, appearance), fps, config)
    return {"selection_equal_to_saved": equality, "camera_counts": meta, "association": result}


def main():
    old, new, replay_file, outfile = map(Path, sys.argv[1:])
    config = load_association_config(players_per_side=2)
    reference, scene = store(old, "clip_002"), store(new, "clip_002")
    replay = json.loads(replay_file.read_bytes())
    results = {"detection": detections(reference, scene), "identities": trace(scene, replay, config)}
    for name, geometry in (("same", scene), ("old", reference)):
        results[f"reselection_{name}"] = reselect(scene, geometry)
    outfile.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
