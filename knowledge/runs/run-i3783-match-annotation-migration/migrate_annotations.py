"""Convert and compare match annotations without editing the historical inputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tarfile
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np

from src.tennis_scene.ball_events.annotation import BallEventAnnotation, LEGACY_NOTE_SOURCE
from src.tennis_scene.ball_positions import MatchBallPositions, read_ball_positions
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.point_outcomes import (
    PointOutcomeReview, apply_point_reviews, draft_point, outcome_annotation_sha256,
    point_sha256, read_match_point_outcomes, review_input_sha256, verify_outcome_media,
)
from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.utils.io import sync_directory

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


# Exact source/verification sentences inspected for #3783. An unreviewed
# sentence containing a legacy name might also carry an observation.
SOURCE_SENTENCE_SHA256 = {
    "0a12211b809ca8e29c660be21007d42b2e483b35b0d72e9e8ee7980b22b4b9d6",
    "1faf2428d093f637d8ff4f89077aa257d0f4c6d439b9bcbe08f2a3088bb35fc4",
    "211732da885735a69ca858fb1d7518ec53515c5d50972a92c3be6550da0b84db",
    "383349db1d67988721aa00d8f232486249f8bd41003d9845e9562dad69e9d5bf",
    "38b15a4c07d87551368054a7b98c1a21cb3e2c7d90ed3463e12a4ea4191de284",
    "48d015c66c73c8601550ad4b676b446139f189559dbc4eb18d7a417680e0d028",
    "4c5a1cc1bcb213a87d4d1f64ee0e03cbdec117d1016ce983ab06910116373b71",
    "6c0834be13dd3080556c7c3c994ad399ac283946160f2537c8e8d969c02a2658",
    "86fb10dd5dbefcb16b98369fbb36039f5ccf7286ecd83c66f1ac57fbf91c37ba",
    "d40e13c9679453e75b2d46d353202264bd6b6a0f106c6e2f31dca94d5b074e20",
    "e7b6d1a120af89c2a038f5414a021c2ec1f99faf20afc1f34b8e4e1f9616ec76",
    "e7da82b50893747fc2e743e2f01e15450258a3478049b59693d1530d848891ae",
    "ea1e85cfc782f6d8b14b970e4725018fc3c00c9faf9429e3a36c52542d5ecd16",
}


def migration_notes(notes: str, clip: str) -> tuple[str, int]:
    remaining = []
    removed = 0
    for sentence in re.findall(r"[^。]*。|[^。]+$", notes):
        if LEGACY_NOTE_SOURCE.search(sentence):
            if sha256(sentence.encode()).hexdigest() not in SOURCE_SENTENCE_SHA256:
                raise ValueError(f"{clip}: review the meaning before deleting this sentence: {sentence!r}")
            removed += 1
        else:
            remaining.append(sentence)
    return "".join(remaining), removed


def patches_from_replays(stage: MatchLayout, drafts: dict, finalized: tuple, original_review: dict, digests: dict):
    points = drafts
    rounds = []
    previous_inputs = {}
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
            previous_inputs[i, leaf] = point_sha256(initial)
            updates.append({
                "clip_name": leaf, "input_sha256": review_input_sha256(initial, digests[clip_id]),
                "provenance": final["provenance"],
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
        points = apply_point_reviews(drafts, review, digests)
        assert points == expected
    installed_before = review.model_dump(mode="json")
    for i, batch in enumerate(installed_before["rounds"]):
        for row in batch["points"]:
            row["input_sha256"] = previous_inputs[i, row["clip_name"]]
    return review, points, installed_before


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


def repair_installed(
    stage: MatchLayout, target: MatchLayout, previous_notes: dict[str, str], previous_review: dict,
) -> None:
    """Compare all preimages before atomically replacing the authorized files."""
    with match_lock(target):
        changes = []
        for name in target.clip_names():
            installed = target.ball_events_json(name)
            target.relative(installed)
            candidate = stage.ball_events_json(name)
            if installed.read_bytes() != candidate.read_bytes():
                new = read(candidate)
                old = {**new, "notes": previous_notes[name]}
                if old == new or read(installed) != old:
                    raise ValueError(f"{name}: installed event differs outside the authorized note deletion")
                changes.append((installed, candidate))
            ball = target.ball_positions_json(name)
            if ball.read_bytes() != stage.ball_positions_json(name).read_bytes():
                raise ValueError(f"{name}: installed ball positions differ")
        review = target.point_outcome_review_json
        target.relative(review)
        if review.read_bytes() != stage.point_outcome_review_json.read_bytes():
            if read(review) != previous_review:
                raise ValueError("Installed review differs outside the authorized input digests")
            changes.append((review, stage.point_outcome_review_json))

        with TemporaryDirectory(dir=target.root, prefix=".annotation-repair-") as path:
            temporary = Path(path)
            prepared = []
            for i, (destination, source) in enumerate(changes):
                backup = temporary / f"old-{i}"
                candidate = temporary / f"new-{i}"
                backup.hardlink_to(destination)
                copyfile(source, candidate)
                with candidate.open("rb") as stream:
                    os.fsync(stream.fileno())
                prepared.append((destination, candidate, backup))
            replaced = []
            try:
                for destination, candidate, backup in prepared:
                    candidate.replace(destination)
                    replaced.append((destination, backup))
                for directory in {destination.parent for destination, _ in replaced}:
                    sync_directory(directory)
                check_published(stage, target)
                assert read_match_point_outcomes(target).points == read_match_point_outcomes(stage).points
            except BaseException:
                for destination, backup in reversed(replaced):
                    backup.replace(destination)
                raise


def migrate(
    data: Path, *, write_match: bool, check_match: bool, staging: Path | None,
    stage_output: Path | None = None, replace_migrated_reviews: bool = False,
) -> None:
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
    if stage_output is not None and (
        stage_output.resolve().is_relative_to(data) or stage_output.name != target.match_id
    ):
        raise ValueError("Choose a new staged match_001 directory outside the data root")
    with TemporaryDirectory(prefix="tennis-annotations-", dir=staging) as directory:
        private = Path(directory)
        stage = MatchLayout(private / target.match_id)
        totals = Counter()
        drafts = {}
        digests = {}
        previous_notes = {}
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
            previous_notes[name] = row["notes"]
            notes, removed_sentences = migration_notes(row["notes"], name)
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
                **{key: row[key] for key in ("events", "excluded_events", "unlabelable")},
                "notes": notes,
                "point_outcome": {**point, "created_by": model.removeprefix("ai:"), "serve_observations": observations,
                                  "protocol": raw_draft["protocol"]},
            })
            event_path = stage.ball_events_json(name)
            event_path.parent.mkdir(parents=True, exist_ok=True)
            event_path.write_bytes(event_file.model_dump_json(exclude_unset=True).encode() + b"\n")
            reread = read(event_path)
            for key in ("events", "excluded_events", "unlabelable"):
                assert reread[key] == row[key], (name, key)
            assert reread["notes"] == notes and LEGACY_NOTE_SOURCE.search(notes) is None
            if replace_migrated_reviews:
                verify_outcome_media(target, event_file)
            digests[clip.clip_id] = outcome_annotation_sha256(event_file)
            drafts[clip.clip_id] = draft_point(event_file)
            assert drafts[clip.clip_id] == native_point(estimates[archived_id])
            counts.update(events=len(row["events"]), excluded=len(row["excluded_events"]),
                          unknown=int((~event_file.coverage()).sum()), visual_serves=len(observations))
            if removed_sentences:
                counts.update(note_files=1, removed_note_sentences=removed_sentences)
            totals.update(counts)
            print(json.dumps({
                "clip": name, **counts, "removed_note_sentences": removed_sentences,
                "notes_before_sha256": sha256(row["notes"].encode()).hexdigest(),
                "notes_after_sha256": sha256(notes.encode()).hexdigest(),
            }, sort_keys=True))
        versions = documented_reviews(data, private)
        review, verified, previous_review = patches_from_replays(
            stage, drafts, versions, read(data / GT / "review_v2/terminal_cause_gt.review.v2.json"), digests,
        )
        write(stage.point_outcome_review_json, review)
        result = read_match_point_outcomes(stage)
        assert result.points == verified
        assert totals == Counter(
            clips=69, rows=184912, usable=180779, outside=4133, events=620, excluded=293,
            unknown=1885, visual_serves=25, note_files=54, removed_note_sentences=85,
        )
        assert len(result.points) == 69 and len(result.serve_observations()) == 23
        if write_match:
            publish(stage, target)
        if replace_migrated_reviews:
            repair_installed(stage, target, previous_notes, previous_review)
        if check_match:
            with match_lock(target, exclusive=False):
                check_published(stage, target)
        if stage_output is not None:
            copytree(stage.root, stage_output)
        print(json.dumps({
            **totals, "published": write_match, "installed_checked": check_match or replace_migrated_reviews,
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
    mode.add_argument("--stage-output", type=Path)
    mode.add_argument("--replace-migrated-reviews", action="store_true")
    args = parser.parse_args()
    migrate(
        args.data_root.resolve(), write_match=args.publish, check_match=args.check_match,
        staging=args.staging_directory, stage_output=args.stage_output,
        replace_migrated_reviews=args.replace_migrated_reviews,
    )
