"""Verify the IDs and selected scene samples independently of the exporter."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

mode, raw_out, raw_root = sys.argv[1:]
out, data_root = Path(raw_out), Path(raw_root)
audit = json.loads((out / f"{mode}-audit.json").read_text())
export = json.loads((out / f"{mode}-scenes.json").read_text())
ledger = json.loads((out / f"{mode}-facts.json").read_text())
scenes = export["records"]
held = {row["id"] for row in ledger["records"] if row["decision"] == "held"}
held_scenes = {key for key, row in scenes.items() if row["decision"] == "held"}
assert held_scenes == held
wrong = {key for key, row in scenes.items() if row["decision"] == "confirmed"}
assert len(wrong) == sum(row.get("confirmed_wrong", 0) for row in audit["groups"])
assert all(scenes[key]["correct"] is False for key in wrong)
assert all("correct" not in row and "reference" not in row for row in scenes.values() if row["split"] == "test")
assert all(len(row["players"]) == 4 for row in export["clips"].values())
assert len({key for key in scenes}) == len(scenes)
assert all(not Path(video["path"]).is_absolute() and (data_root / video["path"]).is_file()
           for clip in export["clips"].values() for video in clip["videos"])
release = data_root / "tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
manifest = json.loads((release / "manifest.json").read_text())
archives = {row["clip_id"]: release / row["exports"]["scene/scene"]["path"] for row in manifest["clips"]}
events = {row["subject"]["event_id"]: row["subject"]["frame"] for row in ledger["records"]
          if row["kind"] == "contact_kind"}
for clip_id, context in export["clips"].items():
    assert all(events[event["id"]] == event["frame"] for event in context["events"])
clip_ids = sorted(export["clips"])
samples = set(clip_ids[::max(1, len(clip_ids) // 8)])
samples.update(
    clip_id for clip_id in clip_ids
    if any(xyz is None for xyz in export["clips"][clip_id]["ball_xyz_m"])
)
sample_count = 0
for clip_id in sorted(samples):
    context = export["clips"][clip_id]
    with np.load(archives[clip_id], allow_pickle=False) as scene:
        frames = {0, len(context["ball_xyz_m"]) // 2, len(context["ball_xyz_m"]) - 1}
        for mask in (scene["ball_3d_valid"], *scene["player_valid"]):
            if (~mask).any():
                frames.add(int((~mask).argmax()))
        for frame in frames:
            ball = scene["ball_3d"][frame].tolist() if scene["ball_3d_valid"][frame] else None
            assert context["ball_xyz_m"][frame] == ball
            for index, track in enumerate(context["players"]):
                assert track["local_player_id"] == scene["player_track_ids"][index]
                expected = scene["player_position"][index, frame].tolist() if scene["player_valid"][index, frame] else None
                assert track["xyz_m"][frame] == expected
        sample_count += len(frames)
path = Counter(row["kind"] for row in ledger["records"] if (row["metadata"] or {}).get("prediction_path"))
if mode == "reviewed_sequence":
    assert sum(path.values()) == 99
assert not any(row["prediction_missing_reason"] == "prediction_requires_statistics_runtime" for row in ledger["records"])
print(json.dumps({
    "held": len(held), "wrong_confirmed": len(wrong), "scenes": len(scenes),
    "scene_clips": len(export["clips"]), "sampled_clips": len(samples), "sampled_frames": sample_count,
    "path_predictions": dict(path),
}, sort_keys=True))
