"""One-time migration and parity receipts for the four-camera match."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.tennis_scene.generate_dataset.manifest import CLIP_SCHEMA_VERSION, ClipManifest
from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    ClipSource,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.storage import load_annotation, save_annotation
from src.tennis_scene.match_layout import HUMAN_AUTHOR, MatchLayout
from src.utils.io import write_json_atomic

CAMERAS = tuple(f"cam{i}" for i in range(4))
CLIPS = tuple(f"clip_{i:03d}" for i in range(69))
PROJECTS_PIN = "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0"


def require(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError(label)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def inventory(paths: list[Path], root: Path) -> list[dict[str, str | int]]:
    rows = []
    for path in sorted(paths):
        stat = path.stat()
        rows.append({
            "path": path.relative_to(root).as_posix(),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    return rows


def old_inventory(raw: Path, projects: Path, index: Path, clips: Path) -> list[Path]:
    # Limit the audit to the source recording and clip export input namespace.
    return [projects, index, *[p for p in raw.rglob("*") if p.is_file()],
            *[p for p in clips.rglob("*") if p.is_file()]]


def sources(project: dict[str, Any], root: Path, raw: Path, layout: MatchLayout) -> list[ClipSource]:
    require(tuple(row["camera_id"] for row in project["sources"]) == CAMERAS, "source camera order")
    result = []
    for row in project["sources"]:
        camera = row["camera_id"]
        require(root / row["path"] == raw / f"{camera}.mp4", f"{camera}: old camera path")
        result.append(ClipSource(layout.raw_video(camera), camera, row["offset_sec"]))
    return result


def clip_document(original: dict[str, Any], layout: MatchLayout, name: str) -> dict[str, Any]:
    clip = {
        key: value for key, value in original.items()
        if key not in {"version", "dataset_id", "video_id", "clip_name", "clip_id", "sync_source",
                       "video_paths", "cameras"}
    }
    cameras = []
    for row in original["cameras"]:
        camera = row["camera_id"]
        cameras.append({
            **row,
            "video": layout.relative(layout.clip_video(name, camera)),
            "source_path": layout.relative(layout.raw_video(camera)),
        })
    return {
        **clip, "schema_version": CLIP_SCHEMA_VERSION, "created_by": HUMAN_AUTHOR,
        "clip_id": layout.clip_id(name), "video_paths": [camera["video"] for camera in cameras],
        "cameras": cameras,
    }


def link(old: Path, new: Path) -> None:
    new.parent.mkdir(parents=True, exist_ok=True)
    require(old.is_file() and not old.is_symlink(), f"{old.name}: expected an ordinary source file")
    os.link(old, new)


def migrate(root: Path, target: MatchLayout, receipt: Path, *, staging_root: Path) -> dict[str, Any]:
    raw = root / "tennis_multiview/raw/meiji_4cam/video_000"
    processed = root / "tennis_multiview/processed/meiji_4cam"
    projects = processed / "projects.json"
    index = processed / "dataset/dataset.json"
    clips = index.parent / "videos/video_000/clips"

    require(not target.root.exists(), "The target match already exists")
    require(sha256(projects) == PROJECTS_PIN, "Old score ledger SHA-256 mismatch")
    original_files = inventory(old_inventory(raw, projects, index, clips), root)
    write_json_atomic(receipt / "old-before.json", original_files)

    old_project = json.loads(projects.read_text(encoding="utf-8"))["projects"]["video_000"]
    intervals = old_project["clips"]
    by_name = {entry["name"]: entry for entry in intervals}
    require(len(intervals) == len(by_name) == 69 and set(by_name) == set(CLIPS), "old clip interval count or IDs")
    old_records = json.loads(index.read_text(encoding="utf-8"))["clips"]
    require(len(old_records) == 69 and {row["clip_name"] for row in old_records} == set(CLIPS), "old clip inventory")

    with TemporaryDirectory(prefix="match-input-", dir=staging_root) as temporary:
        layout = MatchLayout(Path(temporary) / target.match_id)
        layout.root.mkdir()
        media = [(raw / f"{cam}.mp4", layout.raw_video(cam)) for cam in CAMERAS]
        audio = sorted((raw / "audio").glob("*.m4a"))
        require(len(audio) == 2, "old attached audio count")
        media.extend((path, layout.raw_dir / "audio" / path.name) for path in audio)
        for row in old_records:
            name = row["clip_name"]
            old_dir = clips / name
            require(row["path"] == old_dir.relative_to(index.parent).as_posix(), f"{name}: old clip path")
            original = json.loads((old_dir / "clip.json").read_text(encoding="utf-8"))
            require(
                original["clip_id"] == row["clip_id"] == f"video_000/{name}"
                and tuple(original["camera_ids"]) == CAMERAS
                and original["global_start_sec"] == by_name[name]["start_sec"]
                and original["global_end_sec"] == by_name[name]["end_sec"],
                f"{name}: old clip identity or timeline",
            )
            for camera in original["cameras"]:
                camera_id = camera["camera_id"]
                old_path = old_dir / "media" / f"{camera_id}.mp4"
                require(
                    camera["video"] == old_path.relative_to(old_dir).as_posix()
                    and Path(camera["source_path"]).parts[-5:] == (raw / f"{camera_id}.mp4").relative_to(root).parts
                    and camera["offset_sec"] == old_project["sources"][CAMERAS.index(camera_id)]["offset_sec"],
                    f"{name}/{camera_id}: old camera origin",
                )
                media.append((old_path, layout.clip_video(name, camera_id)))
            write_json_atomic(layout.clip_json(name), clip_document(original, layout, name))
            manifest = ClipManifest.load(layout.clip_dir(name))
            require(
                (manifest.num_frames, manifest.width, manifest.height, manifest.fps)
                == (row["num_frames"], row["width"], row["height"], row["fps"]),
                f"{name}: old export profile",
            )

        for old, new in media:
            link(old, new)
        project = HumanAnnotationProject(
            match_id=layout.match_id,
            sources=sources(old_project, root, raw, layout),
            clips=[
                Clip(row["name"], row["start_sec"], row["end_sec"], ClipScore.from_dict(row["score"]))
                for row in intervals
            ],
            match=MatchSettings.from_dict(old_project["match"]),
        )
        save_annotation(layout, project)
        saved, digest = load_annotation(layout)
        require(saved.match is not None and saved.match.to_dict() == old_project["match"], "match settings")
        require(
            [(source.camera_id, source.offset_sec) for source in saved.sources]
            == [(row["camera_id"], row["offset_sec"]) for row in old_project["sources"]],
            "camera offsets",
        )
        for before, after in zip(intervals, saved.clips, strict=True):
            require(
                (after.name, after.clip_key, after.start_sec, after.end_sec)
                == (before["name"], before["name"], before["start_sec"], before["end_sec"]),
                f"{after.clip_key}: interval",
            )
            require(
                after.score is not None
                and after.score.to_dict() == before["score"]
                and after.score.status == "confirmed",
                f"{after.clip_key}: score",
            )

        paths_before = []
        paths_after = []
        for old, new in media:
            require(old.samefile(new), f"{new.name}: output must be a hard link to the source")
            # A (device, inode) pair identifies the same bytes at both paths.
            digest_media = sha256(old)
            paths_before.append(f"{digest_media}  {old.relative_to(root)}")
            paths_after.append(f"{digest_media}  {target.relative(target.root / new.relative_to(layout.root))}")
        require(len(media) == 282, "raw, audio and clip media count")
        (receipt / "media-before.sha256").write_text("\n".join(paths_before) + "\n", encoding="utf-8")
        (receipt / "media-after.sha256").write_text("\n".join(paths_after) + "\n", encoding="utf-8")

        after = inventory(old_inventory(raw, projects, index, clips), root)
        write_json_atomic(receipt / "old-after.json", after)
        require(original_files == after, "old source inventory changed")
        target.root.parent.mkdir(parents=True, exist_ok=True)
        require(not target.root.exists(), "The target match appeared while verifying")
        layout.root.rename(target.root)

    return {
        "match_id": target.match_id,
        "camera_offsets": 4, "rally_intervals": 69, "confirmed_scores": 69,
        "match_settings_equal": True, "mismatches": 0,
        "raw_video_sha256_equal": 4, "audio_sha256_equal": 2, "clip_video_sha256_equal": 276,
        "same_inode": len(media), "old_file_inventory_equal": len(original_files),
        "annotation_sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve()
    receipt = args.receipt.resolve()
    require(not receipt.is_relative_to(root), "Use a receipt directory outside DATA")
    args.staging_root.mkdir(parents=True, exist_ok=True)
    receipt.mkdir(parents=True)
    result = migrate(root, MatchLayout.under(root, "match_001"), receipt, staging_root=args.staging_root)
    write_json_atomic(receipt / "parity.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
