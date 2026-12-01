"""Verify and freeze the 4cam split, media, and external reference lineage."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator  # type: ignore[import-untyped]
from replay_evidence import CAMERAS, CLIPS, VIDEO

from src.tennis_scene.clip_studio.project import score_rules_from_dict
from src.tennis_scene.generate_dataset.manifest import ClipManifest, DatasetManifest
from src.tennis_scene.pipeline.imports.external_ball_positions import (
    STATUSES,
    read_external_ball_positions,
)
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_scoring import (
    ScoreCount,
    advance_point,
    require_side,
)

BENCHMARK_SHA256 = {
    "multiview-v3": "790f05016e31ff4eb3fa8fc7d681d1a22ff0540928672e2a274a64543cd2a28a",
    "multiview-v4": "8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c",
    "multiview-v5": "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7",
}
REV1 = {"clip_012", "clip_015", "clip_026"}
LEGACY_MEIJI_SPLIT = {"train": "video_002", "val": "video_000", "historical_holdout": "video_001"}


def pinned_json(path: Path, expected: str | None = None) -> tuple[Any, dict[str, str]]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return json.loads(raw), {"path": str(path), "sha256": digest}


def probe(path: Path, entries: str) -> Any:
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", str(path),
    ], timeout=20))


def verify_media(path: Path, expected: dict[str, Any], clip: ClipManifest) -> dict[str, Any]:
    before = path.stat()
    stream, = probe(path, "stream=nb_frames,avg_frame_rate,width,height")["streams"]
    fps = float(Fraction(stream["avg_frame_rate"]))
    if ((int(stream["nb_frames"]), stream["width"], stream["height"]) != (clip.num_frames, clip.width, clip.height)
            or not math.isclose(fps, clip.fps, rel_tol=0, abs_tol=1e-6)):
        raise ValueError(f"Media timeline or size differs from the clip manifest: {path}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f"Media changed during hashing: {path}")
    if digest != expected["sha256"] or (expected["num_frames"], expected["fps"]) != (clip.num_frames, clip.fps):
        raise ValueError(f"Media disagrees with the frozen benchmark: {path}")
    return {"path": str(path), "sha256": digest, "frames": clip.num_frames,
            "fps": stream["avg_frame_rate"], "size_wh": [clip.width, clip.height]}


def compare_intervals(project_rows: list[dict[str, Any]], rows: dict[str, Any], match: dict[str, Any]) -> dict[str, Any]:
    """Check true source ranges and the score chain through deuce."""
    ordered = sorted(project_rows, key=lambda row: row["start_sec"])
    rules = score_rules_from_dict(match["rules"])
    expected = None
    scores = defaultdict(list)
    previous, min_gap = None, None
    for order, project in enumerate(ordered):
        clip_id = f"{VIDEO}/{project['name']}"
        row = rows[clip_id]
        start, end = row["global_interval_sec_half_open"]
        if [start, end] != [project["start_sec"], project["end_sec"]] or start >= end:
            raise ValueError(f"Project timeline differs from the exported clip: {clip_id}")
        if previous is not None:
            gap = start - previous["global_interval_sec_half_open"][1]
            min_gap = gap if min_gap is None else min(gap, min_gap)
            if gap < 0 or any(
                row["media"][cam]["source_frames_inclusive"][0] <= previous["media"][cam]["source_frames_inclusive"][1]
                for cam in CAMERAS
            ):
                raise ValueError(f"Exported point intervals overlap: {clip_id}")
        score = project["score"]
        score_before = score["before"]
        before = ScoreCount(games=tuple(score_before["games"]), points=tuple(score_before["points"]))
        previous_source = "anchor" if expected is None else "chain"
        if (score["status"] != "confirmed" or score["before_source"] != previous_source
                or expected is not None and before != expected):
            raise ValueError(f"Point score chain differs at {clip_id}.")
        winner = require_side(score["winner"], "winner")
        expected = advance_point(rules, before, winner)
        scores[before].append(clip_id)
        row["point"] = {"order_in_recording": order, "score_before": score_before, "winner": winner}
        previous = row
    return {"minimum_clip_gap_seconds": min_gap, "overlapping_intervals": 0, "score_chain_points": len(ordered),
            "repeated_deuce_score_states": [
                {"games": key.games, "points": key.points, "clip_ids": values}
                for key, values in scores.items() if len(values) > 1
            ]}


def audit_recordings(data_root: Path, current_project: dict[str, Any], workers: ThreadPoolExecutor) -> dict[str, Any]:
    legacy = data_root / "tennis_multiview/processed/meiji_3cam"
    projects, pin = pinned_json(legacy / "projects.json")
    index, dataset = pinned_json(legacy / "dataset/dataset.json")
    counts = Counter(row["video_id"] for row in index["clips"])
    if {video: counts[video] for video in LEGACY_MEIJI_SPLIT.values()} != {"video_002": 24, "video_000": 12, "video_001": 21}:
        raise ValueError("Local Meiji-3cam clip counts differ from the mixed FT lineage.")
    recordings = {f"meiji_3cam/{video}": projects["projects"][video]["sources"] for video in LEGACY_MEIJI_SPLIT.values()}
    recordings["meiji_4cam/video_000"] = current_project["sources"]
    result = {}
    for group, sources in recordings.items():
        paths = [data_root / row["path"] for row in sources]
        metadata = workers.map(lambda path: probe(path, "format=duration:format_tags=creation_time")["format"], paths)
        result[group] = {
            source["camera_id"]: {"path": str(path), "duration_seconds": float(info["duration"]),
                                  "creation_time": info["tags"]["creation_time"]}
            for source, path, info in zip(sources, paths, metadata, strict=True)
        }
    return {"legacy_meiji_split": LEGACY_MEIJI_SPLIT, "legacy_media_projects": pin, "legacy_clip_dataset": dataset,
            "legacy_clip_counts": dict(counts), "raw_container_metadata": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_root = args.data_root.resolve(strict=True)
    meiji4 = data_root / "tennis_multiview/processed/meiji_4cam"
    dataset = meiji4 / "dataset"
    video_dir = dataset / "videos" / VIDEO
    benchmarks = {}
    benchmark_pins = {}
    for version, sha in BENCHMARK_SHA256.items():
        benchmarks[version], benchmark_pins[version] = pinned_json(meiji4 / "benchmarks" / version / "manifest.json", sha)
    split_names = ("train", "val", "test")
    v3, v4, v5 = (benchmarks[f"multiview-v{i}"] for i in (3, 4, 5))
    splits = {part: v4["splits"][part]["clip_ids"] for part in split_names}
    i2600, i2600_pin = pinned_json(PROJECT_ROOT / "knowledge/runs/group-i2600-motion-fusion/dataset.json")
    assignment = {clip: part for part in split_names for clip in splits[part]}
    if (tuple(map(len, splits.values())) != (47, 11, 11) or set(assignment) != set(CLIPS)
            or i2600["splits"] != splits
            or any(doc["splits"]["seed"] != 42 or any(doc["splits"][part]["clip_ids"] != splits[part]
                   for part in split_names) for doc in (v3, v4, v5))):
        raise ValueError("The fixed #2605/#2600 47/11/11 split does not agree across versions.")

    index, dataset_pin = pinned_json(dataset / "dataset.json")
    records = DatasetManifest.from_dict(index)
    projects, project_pin = pinned_json(meiji4 / "projects.json")
    project = projects["projects"][VIDEO]
    if (records.dataset_id != "meiji_4cam" or set(records.clips) != set(CLIPS)
            or {f"{VIDEO}/{row['name']}" for row in project["clips"]} != set(CLIPS)):
        raise ValueError("The project or dataset does not match the 69-clip benchmark.")
    source_paths = {source["camera_id"]: source for source in project["sources"]}
    event_dir = video_dir / "clip_000-068_ball_events_v2"
    schema, schema_pin = pinned_json(event_dir / "meiji_event_labels.v2.schema.json", v4["provenance"]["annotation_schema_sha256"])
    event_validator = Draft202012Validator(schema)
    ref_original = video_dir / "clip_000-068_ball_positions"
    ref_rev1 = video_dir / "clip_000-068_ball_positions_rev1"
    if ({path.name.removesuffix("_ball_positions.json") for path in ref_rev1.glob("*_ball_positions.json")} != REV1
            or {path.name.removesuffix("_ball_positions.json") for path in ref_original.glob("*_ball_positions.json")}
            != {key.split("/")[1] for key in CLIPS}):
        raise ValueError("External 2D reference coverage differs from the agreed original + rev1 overlay.")
    base_rows, rows_v4, rows_v5 = ({row["clip_id"]: row for row in doc["clips"]} for doc in (v3, v4, v5))
    rows: dict[str, Any] = {}
    external_counts: Counter[str] = Counter()
    media_hashes: Counter[str] = Counter()

    with ThreadPoolExecutor(max_workers=4) as workers:
        for clip_id in CLIPS:
            record = records.clips[clip_id]
            baseline = rows_v4[clip_id]
            for other in (base_rows[clip_id], rows_v5[clip_id]):
                if any(baseline[key] != other[key] for key in ("clip_json", "cameras", "frames", "fps")):
                    raise ValueError(f"Benchmark versions differ on the media for {clip_id}.")
            clip_dir = dataset / record.path
            clip_raw, clip_pin = pinned_json(clip_dir / "clip.json", baseline["clip_json"]["sha256"])
            clip = ClipManifest.from_dict(clip_raw, clip_dir=clip_dir)
            if ((clip.clip_id, clip.camera_ids, clip.num_frames, clip.fps, clip.width, clip.height)
                    != (clip_id, CAMERAS, record.num_frames, record.fps, record.width, record.height)):
                raise ValueError(f"Dataset and clip metadata differ: {clip_id}.")
            media = {}
            probes = []
            for i, camera in enumerate(CAMERAS):
                expected = baseline["cameras"][i]
                source = clip_raw["cameras"][i]
                media_path = clip.media_path(camera)
                if (expected["camera_id"] != camera or (dataset / expected["path"]).resolve() != media_path.resolve()
                        or source["offset_sec"] != source_paths[camera]["offset_sec"]
                        or not str(source["source_path"]).endswith("/" + source_paths[camera]["path"])):
                    raise ValueError(f"Camera export wiring disagrees with benchmark or project: {clip_id}/{camera}")
                future = workers.submit(verify_media, media_path, expected, clip)
                probes.append((camera, source, future))
            for camera, source, future in probes:
                row = future.result()
                row["source_frames_inclusive"] = [source["source_frame_start"], source["source_frame_end"]]
                row["raw_source_path"] = source_paths[camera]["path"]
                row["source_fps"] = source["source_fps"]
                media[camera] = row
                media_hashes[row["sha256"]] += 1

            filename = f"{clip.clip_name}_ball_positions.json"
            initial = read_external_ball_positions(ref_original / filename, clip)
            use_rev1 = clip.clip_name in REV1
            selected_path = (ref_rev1 if use_rev1 else ref_original) / filename
            external = read_external_ball_positions(selected_path, clip) if use_rev1 else initial
            external_doc, external_pin = pinned_json(selected_path, external.sha256)
            counts = {name: int((external.status == code).sum()) for code, name in enumerate(STATUSES)}
            external_counts.update(counts)
            event, event_pin = pinned_json(event_dir / baseline["ball_events"]["annotation_file"], baseline["ball_events"]["annotation_sha256"])
            event_validator.validate(event)
            if ((event["clip_id"], event["frames"], event["fps"]) != (clip_id, clip.num_frames, clip.fps)
                    or event["source_v1_annotation_sha256"] != base_rows[clip_id]["ball_events"]["annotation_sha256"]):
                raise ValueError(f"Event annotation timeline or v1 source differs from the benchmark: {clip_id}")
            rows[clip_id] = {
                "split": assignment[clip_id], "frames": clip.num_frames, "fps": clip.fps, "size_wh": [clip.width, clip.height],
                "global_interval_sec_half_open": [clip_raw["global_start_sec"], clip_raw["global_end_sec"]],
                "clip_manifest": clip_pin, "media": media, "event_annotation": event_pin,
                "external_2d_reference": {
                    **external_pin, "version": "rev1" if use_rev1 else "original", "input_filenames": external.input_files,
                    "original_sha256": initial.sha256, "status_counts": counts,
                    "status_definitions": external_doc["metadata"].get("status_definitions"),
                    "position_changes_from_original": int((external.uv_px != initial.uv_px).any(axis=-1).sum()),
                    "status_changes_from_original": int((external.status != initial.status).sum()),
                },
            }
        recordings = audit_recordings(data_root, project, workers)
    intervals = compare_intervals(project["clips"], rows, project["match"])
    if len(media_hashes) != len(CLIPS) * len(CAMERAS):
        raise ValueError("Two camera-clips have identical media hashes.")
    summary = {
        "clips": len(CLIPS), "camera_clips": len(media_hashes), "frames_per_view_sum": sum(row["frames"] for row in rows.values()),
        "external_status_counts": dict(external_counts), "external_rev1_clips": sorted(REV1), **intervals,
    }
    output = {
        "schema": "i2741_meiji4_input_manifest_v1", "dataset": dataset_pin, "project": project_pin,
        "benchmarks": benchmark_pins, "event_schema": schema_pin, "i2600_split_record": i2600_pin,
        "splits": splits, "split_seed": 42, "clips": rows, "recording_comparison": recordings, "summary": summary,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json_atomic(args.output, output)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
