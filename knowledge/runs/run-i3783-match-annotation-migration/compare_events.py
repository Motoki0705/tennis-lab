"""Compare the installed annotation reader with three published CPU event arrays."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from migrate_annotations import LEGACY_NOTE_SOURCE, migration_notes

from src.tasks.ball_refiner_3d.post_training.dataset import MeijiBenchmark
from src.tasks.event_vlm.context import context_report
from src.tasks.event_vlm.sources import read_match_events
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.components.events.event_detection import (
    EventDetectionConfig, EventDetectionInput, EventDetectionModule,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256

MEIJI = Path("data/tennis_multiview/processed/meiji_4cam")
MATCH = Path("data/tennis_multiview/matches/match_001")
RELEASE = MEIJI / "benchmarks/multiview-v6"
RELEASE_SHA = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
ORIGINAL = MEIJI / "dataset/videos/video_000/clip_000-068_ball_events_v2"
COLUMNS = ("frame", "kind", "status", "subtype", "side", "frame_uncertainty", "coverage")
REPRESENTATIVE = {"clip_009", "clip_011", "clip_026"}


def compare_clip(layout: MatchLayout, release: dict, clip: ClipManifest, original: dict) -> int:
    metadata_ref = release["exports"]["scene/metadata"]
    metadata_bytes = (RELEASE / metadata_ref["path"]).read_bytes()
    assert sha256(metadata_bytes).hexdigest() == metadata_ref["sha256"]
    metadata = json.loads(metadata_bytes)
    assert (clip.fps, clip.num_frames) == (release["fps"], release["frames"])
    videos = []
    for camera in release["cameras"]:
        camera_id = camera["camera_id"]
        video = layout.clip_video(clip.clip_name, camera_id)
        digest = dual_sha256(video)
        assert digest == camera["sha256"]
        videos.append(SourceVideo(
            camera_id, video, digest, clip.num_frames, clip.fps, clip.width, clip.height,
        ))
    empty = np.empty(0, dtype=np.float32)
    scene = SceneResult(
        clip.num_frames, clip.fps, clip.width, clip.height, empty, empty, empty, empty,
        metadata={"scene_schema_version": 2, "dataset_clip_id": clip.clip_id,
                  "court_reference": metadata["court_reference"]},
    )
    config = EventDetectionConfig("annotation", match_directory=layout.root)
    module = EventDetectionModule(config, clip.clip_id)
    result = module.process(EventDetectionInput(ClipSource(clip.clip_id, tuple(videos)), scene))
    with np.load(RELEASE / release["exports"]["scene/scene"]["path"], allow_pickle=False) as export:
        for name in COLUMNS:
            key = f"ball_event_{name}"
            actual, expected = getattr(result, key), export[key]
            assert actual.dtype == expected.dtype, (clip.clip_name, key)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{clip.clip_name} {key}")
    assert result.event_evidence["excluded_events"] == original["excluded_events"]
    return len(COLUMNS)


def verify() -> None:
    manifest = (RELEASE / "manifest.json").read_bytes()
    assert sha256(manifest).hexdigest() == RELEASE_SHA
    layout = MatchLayout(MATCH.resolve(strict=True))
    stats: Counter = Counter()
    representative = {}
    for row in json.loads(manifest)["clips"]:
        name = row["clip_id"].split("/")[-1]
        clip = ClipManifest.load(layout.clip_dir(name))
        original = json.loads((ORIGINAL / f"{name}_ball_events.json").read_bytes())
        annotation = read_event_annotation(layout.ball_events_json(name))
        raw = annotation.model_dump(mode="json", exclude_unset=True)
        for field in ("events", "excluded_events", "unlabelable"):
            assert raw[field] == original[field], (name, field)
        notes, removed = migration_notes(original["notes"], name)
        assert raw["notes"] == notes, name
        assert LEGACY_NOTE_SOURCE.search(json.dumps(raw, ensure_ascii=False)) is None, name
        counts = {
            "events": len(annotation.events), "excluded": len(annotation.excluded_events),
            "unknown": int((~annotation.coverage()).sum()), "intervals": len(annotation.unlabelable),
            "removed_note_sentences": removed,
        }
        stats.update(counts)
        stats["clips"] += 1
        stats["note_files"] += bool(removed)
        print(json.dumps({"clip": name, **counts}, sort_keys=True))
        if name in REPRESENTATIVE:
            assert counts["excluded"] > 0 and counts["unknown"] > 0
            assert any(event.kind == "net" for event in annotation.events)
            representative[name] = compare_clip(layout, row, clip, original)

    _, clips = read_match_events(layout.root)
    assert len(clips) == 69
    context = context_report([clip for clip in clips if clip.split == "train"])
    assert (context["clip_count"], context["event_count"]) == (47, 414)
    sources = MeijiBenchmark.load(RELEASE, RELEASE_SHA, match_directory=layout.root)
    refiner_labels = 0
    for clip in clips:
        labels, digest = sources.labels(clip.clip_id)
        assert digest == clip.event_asset.sha256
        np.testing.assert_array_equal(labels.coverage, clip.coverage)
        assert sorted((e.frame, e.kind, e.subtype, e.status) for e in labels.events) == sorted(
            (e.original_frame, e.kind, e.subtype, e.annotation_status)
            for e in clip.events if e.kind != "unknown"
        )
        refiner_labels += len(labels.events)
    assert refiner_labels == 620
    assert stats == {
        "clips": 69, "events": 620, "excluded": 293, "unknown": 1885, "intervals": 33,
        "note_files": 54, "removed_note_sentences": 85,
    }
    assert set(representative) == REPRESENTATIVE
    print(json.dumps({
        **stats, "release_manifest_sha256": RELEASE_SHA, "array_matches": representative,
        "event_vlm_train": {"clips": 47, "events": 414},
        "ball_refiner": {"clips": len(clips), "events": refiner_labels}, "mismatches": 0,
    }, sort_keys=True))


if __name__ == "__main__":
    verify()
