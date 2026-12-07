"""Convert and compare match annotations without editing the historical inputs."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tarfile
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np

from src.tennis_scene.ball_events.annotation import BallEventAnnotation
from src.tennis_scene.ball_positions import MatchBallPositions, read_ball_positions
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.point_outcomes import (
    PointOutcomeReview, apply_point_reviews, draft_point, point_sha256, read_match_point_outcomes,
)
from src.tennis_scene.match_layout import MatchLayout, match_lock

PROJECT = Path.cwd()
C1 = "39353aec192b49430e4a88a6f1f92f7d2808bb1f"
BEFORE = "cf28ce78ec8d3ffd245b0a401d09e3e83007c190"
RECONSTRUCTION = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955"
MEIJI = Path("tennis_multiview/processed/meiji_4cam")
SOURCES = MEIJI / "dataset/videos/video_000"
GT = MEIJI / "point_outcome_gt"
BALL_REVISIONS = {"clip_012", "clip_015", "clip_026"}
ACTORS = ("human:owner", "human:human")
DATES = ("2026-11-29", "2026-12-05")

C1_REPLAY = """
import json
import sys
from pathlib import Path
project, data, destination = map(Path, sys.argv[1:])
sys.path[:0] = [
    str(Path.cwd()), str(Path.cwd() / "knowledge/runs/run-i2753-terminal-cause-gt"),
    str(project / "knowledge/runs/run-i3494-terminal-cause-gt-v2"),
]
import finalize_gt, build_reference
def capture(path, raw):
    assert path.read_bytes() == raw, path.name
    (destination / path.name).write_bytes(raw)
finalize_gt.freeze = capture
build_reference.freeze = capture
finalize_gt.make_final(data)
build_reference.build_reference(
    data, data / "tennis_multiview/processed/meiji_4cam/point_outcome_gt/review_v2/terminal_cause_gt.review.v2.json",
    project / "knowledge/runs/run-i3494-terminal-cause-gt-v2/review_targets.json",
)
"""


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(document.canonical_bytes() + b"\n")


def old_ball_reader():
    historical = "src/tennis_scene/pipeline/imports/external_ball_positions.py"
    source = subprocess.check_output(["git", "show", f"{BEFORE}:{historical}"])
    module = ModuleType("archived_external_ball_reader")
    sys.modules[module.__name__] = module
    exec(compile(source, historical, "exec"), module.__dict__)
    return module


def documented_reviews(data: Path, directory: Path) -> tuple[list[dict], list[dict]]:
    files = subprocess.check_output([
        "git", "archive", C1, "src", "knowledge/runs/run-i2753-terminal-cause-gt",
    ])
    old = directory / "archived_code"
    old.mkdir()
    with tarfile.open(fileobj=BytesIO(files)) as archive:
        archive.extractall(old, filter="data")
    subprocess.run(
        [sys.executable, "-B", "-c", C1_REPLAY, str(PROJECT), str(data), str(directory)],
        cwd=old, check=True,
    )
    return tuple(
        read(directory / f"terminal_cause_gt.v{version}.json")["points"]
        for version in (1, 2)
    )


def native_ball(clip: ClipManifest, original: dict) -> MatchBallPositions:
    return MatchBallPositions.model_validate({
        "schema_version": 1, "clip_id": clip.clip_id, "created_by": "unknown_external_ai",
        "coordinate_system": "native_pixels_top_left", "width": clip.width, "height": clip.height,
        "fps": clip.fps, "num_frames": clip.num_frames, "metadata": original["metadata"],
        "cameras": {
            camera: {
                "input_file": stream["input_file"], "source": None, "target": None,
                "metadata": {k: v for k, v in stream.items() if k not in ("input_file", "frames")},
                "frames": [
                    {
                        "frame": row["frame"], "xy": (row["x"], row["y"]), "state": row["status"],
                        "confidence": row["confidence"], "reported_visibility": row["visible_in_frame"],
                        "time_seconds": row["time_seconds"], "support_frames": None, "pts": None,
                        "occlusion": None, "break_before": None, "notes": None,
                    }
                    for row in stream["frames"]
                ],
            }
            for camera in clip.camera_ids
            for stream in (original["cameras"][f"{clip.clip_name}_{camera}"],)
        },
    })


def compare_ball(path: Path, clip: ClipManifest, legacy: Path, document: dict, original_reader) -> Counter:
    before = original_reader.read_external_ball_positions(legacy, clip)
    after = read_ball_positions(path, clip)
    for original, converted in (
        (before.uv_px, after.uv_px), (before.usable, after.usable),
        (before.status, after.status), (before.reported_visibility, after.reported_visibility),
        (np.where(before.usable[..., None], before.uv_px, 0).astype(np.float32), after.triangulation_uv),
        ((~before.usable).astype(np.uint8), after.rejection),
    ):
        assert original.dtype == converted.dtype
        np.testing.assert_array_equal(original, converted, err_msg=clip.clip_id)
    assert after.camera_ids == before.camera_ids and after.input_files == before.input_files
    assert document["metadata"] == read(path)["metadata"]
    reread = read(path)
    for camera in clip.camera_ids:
        stream = reread["cameras"][camera]
        ref = document["cameras"][f"{clip.clip_name}_{camera}"]
        restore = [
            {
                "frame": row["frame"], "x": row["xy"][0], "y": row["xy"][1], "status": row["state"],
                "confidence": row["confidence"], "visible_in_frame": row["reported_visibility"],
                "time_seconds": row["time_seconds"],
            }
            for row in stream["frames"]
        ]
        assert {"input_file": stream["input_file"], **stream["metadata"], "frames": restore} == ref
    return Counter(rows=after.usable.size, usable=int(after.usable.sum()), outside=int((~after.usable).sum()))


def native_point(row: dict) -> dict:
    return {**row, "clip_id": f"match_001/{row['clip_id'].split('/')[1]}"}


def patches_from_replays(stage: MatchLayout, drafts: dict, finalized: tuple, original_review: dict):
    points = drafts
    rounds = []
    assert original_review["reviewer_id"] == "human"
    raw_review = {entry["clip_id"].split("/")[-1]: entry for entry in original_review["points"]}
    for i, reproduced in enumerate(finalized):
        expected = {point["clip_id"]: point for row in reproduced for point in (native_point(row),)}
        updates = []
        for clip_id, final in expected.items():
            initial = points[clip_id]
            leaf = clip_id.split("/")[-1]
            observed = raw_review.get(leaf) if i == 1 else None
            if (i == 0 and initial == final) or (i == 1 and observed is None):
                assert initial == final, clip_id
                continue
            assert final["reviewer"] == ACTORS[i]
            assert initial.keys() <= final.keys()
            updates.append({
                "clip_name": leaf, "input_sha256": point_sha256(initial), "provenance": final["provenance"],
                "changes": {
                    key: value for key, value in final.items()
                    if key not in ("reviewer", "provenance") and (key not in initial or initial[key] != value)
                },
                "reviewed": None if observed is None else {
                    k: v for k, v in observed.items() if k not in ("clip_id", "point_key", "match_point_key", "note")
                },
                "note": None if observed is None else observed["note"],
            })
        assert len(updates) == (1, 37)[i]
        rounds.append({"date": DATES[i], "reviewer": {"kind": "human", "role": ACTORS[i].split(":")[1]}, "points": updates})
        review = PointOutcomeReview.model_validate_json(json.dumps({
            "schema_version": 1, "match_id": stage.match_id, "created_by": "human", "rounds": rounds,
        }))
        points = apply_point_reviews(drafts, review)
        assert points == expected
    return review, points


def check_published(stage: MatchLayout, target: MatchLayout) -> None:
    source = stage.root / "ai_annotation"
    installed = target.root / "ai_annotation"
    planned = {path.relative_to(source) for path in source.glob("*/*.json")}
    actual = {path.relative_to(installed) for path in installed.glob("*/*.json")}
    if actual != planned:
        raise ValueError("Match AI annotation inventory differs from the conversion")
    for path in sorted(planned):
        target.relative(installed / path)
        if (source / path).read_bytes() != (installed / path).read_bytes():
            raise ValueError(f"Installed AI annotation differs: {path.as_posix()}")
    target.relative(target.point_outcome_review_json)
    if stage.point_outcome_review_json.read_bytes() != target.point_outcome_review_json.read_bytes():
        raise ValueError("Installed human point review differs")


def publish(stage: MatchLayout, target: MatchLayout) -> None:
    ai = target.root / "ai_annotation"
    reviews = target.point_outcome_review_json
    target.relative(ai)
    target.relative(reviews)
    with match_lock(target):
        if ai.exists() and reviews.exists():
            check_published(stage, target)
            return
        if ai.exists() or reviews.exists():
            raise FileExistsError("A partial migration already exists. Verify the installed files.")
        if stage.root.stat().st_dev != target.root.stat().st_dev:
            raise ValueError("Choose a staging directory on the match filesystem")
        reviews.hardlink_to(stage.point_outcome_review_json)
        try:
            (stage.root / "ai_annotation").rename(ai)
        except OSError:
            reviews.unlink()
            raise


def migrate(data: Path, *, write_match: bool, check_match: bool, staging: Path | None) -> None:
    target = MatchLayout.under(data, "match_001")
    manifest_path = data / MEIJI / "benchmarks/multiview-v6/manifest.json"
    assert sha256(manifest_path.read_bytes()).hexdigest() == RECONSTRUCTION
    manifest = read(manifest_path)
    events = data / SOURCES / "clip_000-068_ball_events_v2"
    raw_draft = read(data / GT / "terminal_cause_gt.draft.v1.json")
    estimates = {row["clip_id"]: row for row in raw_draft["points"]}
    with (data / GT / "observations_v1/serves.tsv").open() as stream:
        visual = list(csv.DictReader(stream, delimiter="\t"))
    assert len(visual) == 25
    assert target.clip_names() == tuple(f"clip_{i:03d}" for i in range(69))
    old_reader = old_ball_reader()
    if staging is not None and staging.resolve().is_relative_to(data):
        raise ValueError("Choose a staging directory outside the data root")
    with TemporaryDirectory(prefix="tennis-annotations-", dir=staging) as directory:
        private = Path(directory)
        stage = MatchLayout(private / target.match_id)
        totals = Counter()
        drafts = {}
        for release in manifest["clips"]:
            archived_id = release["clip_id"]
            name = archived_id.split("/")[-1]
            clip = ClipManifest.load(target.clip_dir(name))
            stage.clip_dir(name).mkdir(parents=True)
            copyfile(target.clip_json(name), stage.clip_json(name))
            positions = data / SOURCES / ("clip_000-068_ball_positions_rev1" if name in BALL_REVISIONS else "clip_000-068_ball_positions")
            legacy = positions / f"{name}_ball_positions.json"
            original = read(legacy)
            ball_path = stage.ball_positions_json(name)
            write(ball_path, native_ball(clip, original))
            counts = compare_ball(ball_path, clip, legacy, original, old_reader)
            counts["clips"] = 1

            row = read(events / f"{name}_ball_events.json")
            point = dict(estimates[archived_id])
            model = point.pop("reviewer")
            assert model.startswith("ai:")
            point.pop("clip_id")
            point.pop("provenance")
            observations = [
                {"source_event_id": f"e{obs['event']}", "result": obs["result"],
                 "fault_cause": None if obs["fault_cause"] == "-" else obs["fault_cause"]}
                for obs in visual if f"clip_{obs['clip']}" == name
            ]
            event_file = BallEventAnnotation.model_validate({
                "schema_version": 1, "clip_id": clip.clip_id, "created_by": row["labeler"],
                "fps": clip.fps, "num_frames": clip.num_frames,
                "media_sha256": {cam["camera_id"]: cam["sha256"] for cam in release["cameras"]},
                "player_hint_camera": "cam0" if any(e.get("player_hint") for e in row["events"]) else None,
                **{key: row[key] for key in ("events", "excluded_events", "notes", "unlabelable")},
                "point_outcome": {**point, "created_by": model.removeprefix("ai:"), "serve_observations": observations,
                                  "protocol": raw_draft["protocol"]},
            })
            event_path = stage.ball_events_json(name)
            event_path.parent.mkdir(parents=True, exist_ok=True)
            event_path.write_bytes(event_file.model_dump_json(exclude_unset=True).encode() + b"\n")
            reread = read(event_path)
            for key in ("events", "excluded_events", "unlabelable", "notes"):
                assert reread[key] == row[key], (name, key)
            drafts[clip.clip_id] = draft_point(event_file)
            assert drafts[clip.clip_id] == native_point(estimates[archived_id])
            counts.update(events=len(row["events"]), excluded=len(row["excluded_events"]),
                          unknown=int((~event_file.coverage()).sum()), visual_serves=len(observations))
            totals.update(counts)
            print(json.dumps({"clip": name, **counts}, sort_keys=True))
        versions = documented_reviews(data, private)
        review, verified = patches_from_replays(
            stage, drafts, versions, read(data / GT / "review_v2/terminal_cause_gt.review.v2.json"),
        )
        write(stage.point_outcome_review_json, review)
        result = read_match_point_outcomes(stage)
        assert result.points == verified
        assert totals == Counter(clips=69,rows=184912,usable=180779,outside=4133,events=620,excluded=293,unknown=1885,visual_serves=25)
        assert len(result.points) == 69 and len(result.serve_observations()) == 23
        if write_match:
            publish(stage, target)
        if check_match:
            with match_lock(target, exclusive=False):
                check_published(stage, target)
        print(json.dumps({
            **totals, "published": write_match, "installed_checked": check_match,
            "review_counts": [len(batch.points) for batch in review.rounds],
            "composed_points": len(result.points), "point_sha256": result.sha256,
            "mismatches": 0, "c1_replay": "both frozen references byte-identical",
        }, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--staging-directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--check-match", action="store_true")
    args = parser.parse_args()
    migrate(
        args.data_root.resolve(), write_match=args.publish, check_match=args.check_match,
        staging=args.staging_directory,
    )
