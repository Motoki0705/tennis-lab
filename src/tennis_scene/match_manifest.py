"""Generate and verify the portable inventory of a reconstructed match."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import (
    MatchLayout,
    match_lock,
    split_match_clip_id,
    validate_match_id,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.scene_index import (
    has_scene_index_schema,
    resolve_indexed_scene,
)
from src.tennis_scene.pipeline.storage.scene_pointers import stable_scene_pointers
from src.utils.checksum import dual_sha256
from src.utils.io import sync_directory, write_json_atomic

SCHEMA = "tennis_scene.match_manifest"
SCHEMA_VERSION = 1
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class MatchInventory:
    """References from a manifest. Check a file when opening it for use."""

    layout: MatchLayout
    manifest_sha256: str
    checksums_sha256: str
    clips: Mapping[str, dict[str, Any]]
    checksums: Mapping[str, str]

    def reference(self, path: Path) -> dict[str, str]:
        name = self.layout.relative(path)
        if name not in self.checksums:
            raise ValueError(f"File absent from SHA256SUMS: {name}")
        return {"path": name, "sha256": self.checksums[name]}

    def verify_file(self, path: Path) -> str:
        record = self.reference(path)
        if dual_sha256(path) != record["sha256"]:
            raise ValueError(f"Match file checksum mismatch: {record['path']}")
        return record["sha256"]

    def read_json(self, path: Path) -> dict[str, Any]:
        record = self.reference(path)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"Match file checksum mismatch: {record['path']}")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"Expected an object in {record['path']}")
        return value

    def clip_manifest(self, clip_id: str) -> ClipManifest:
        if clip_id not in self.clips:
            raise ValueError(f"Unknown match clip ID: {clip_id}")
        _, name = split_match_clip_id(clip_id)
        directory = self.layout.clip_dir(name)
        return ClipManifest.from_dict(self.read_json(self.layout.clip_json(name)), clip_dir=directory)

    def scene_index(self, clip_id: str) -> tuple[Path, dict[str, Any]]:
        if clip_id not in self.clips:
            raise ValueError(f"Unknown match clip ID: {clip_id}")
        _, name = split_match_clip_id(clip_id)
        root = self.layout.clip_scene_dir(name)
        with stable_scene_pointers(root):
            index = self.read_json(root / "scene.json")
        if (
            not has_scene_index_schema(index)
            or index["source"]["clip_id"] != clip_id
            or document_digest(index["source"]) != index["source_sha256"]
        ):
            raise ValueError(f"{clip_id}: scene source or schema mismatch")
        return root, index


def _read_checksums(raw: bytes) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in raw.decode("utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        path = Path(name)
        if (
            not separator
            or not _DIGEST.fullmatch(digest)
            or path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != name
            or path == Path(".")
            or "\\" in name
            or name in checksums
        ):
            raise ValueError("Invalid or duplicate match checksum entry")
        checksums[name] = digest
    return checksums


def read_match_inventory(directory: Path, *, manifest_sha256: str | None = None) -> MatchInventory:
    """Read the canonical match references without hashing all media and arrays."""
    validate_match_id(directory.name)
    layout = MatchLayout(directory.resolve(strict=True))
    with match_lock(layout, exclusive=False):
        for path in (layout.manifest_json, layout.checksums):
            layout.relative(path)
        raw = layout.manifest_json.read_bytes()
        digest = sha256(raw).hexdigest()
        if manifest_sha256 is not None and digest != manifest_sha256:
            raise ValueError("Match manifest SHA-256 mismatch")
        document = json.loads(raw)
        if (
            document.get("schema") != SCHEMA
            or document.get("schema_version") != SCHEMA_VERSION
            or document.get("match_id") != layout.match_id
        ):
            raise ValueError("Invalid match manifest schema or match ID")
        sums = layout.checksums.read_bytes()
        checksums = _read_checksums(sums)
        if checksums.get("manifest.json") != digest:
            raise ValueError("SHA256SUMS does not identify this match manifest")
        clips = {row["clip_id"]: row for row in document["clips"]}
        if len(clips) != len(document["clips"]) or tuple(clips) != tuple(
            layout.clip_id(name) for name in layout.clip_names()
        ) or not clips:
            raise ValueError("Match manifest clip inventory disagrees with the match directory")
        result = MatchInventory(layout, digest, sha256(sums).hexdigest(), clips, checksums)
        if document["match"] != result.reference(layout.match_json):
            raise ValueError("Match registration reference disagrees with SHA256SUMS")
        for clip_id, row in clips.items():
            _, name = split_match_clip_id(clip_id)
            scene = layout.clip_scene_dir(name)
            if (
                row["clip"] != result.reference(layout.clip_json(name))
                or row["scene"] != result.reference(scene / "scene.json")
                or row["completion"] != result.reference(scene / "annotation.json")
            ):
                raise ValueError(f"{clip_id}: noncanonical clip reference in match manifest")
    return result


def _file_snapshot(layout: MatchLayout) -> dict[str, tuple[int, ...]]:
    files: dict[str, tuple[int, ...]] = {}
    for path in sorted(layout.root.rglob("*")):
        relative = layout.relative(path)
        if path.is_symlink():
            raise ValueError(f"Match inventory requires physical files: {relative}")
        if path.is_dir():
            continue
        if path in (layout.manifest_json, layout.checksums) or path.name.endswith(".lock"):
            continue
        if any(character in relative for character in ("\r", "\n", "\\")):
            raise ValueError(f"Invalid checksum path: {relative!r}")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Match inventory requires a regular file: {relative}")
        files[relative] = (
            info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
        )
    return files


def _file_record(layout: MatchLayout, path: Path, checksums: dict[Path, str]) -> dict[str, str]:
    relative = layout.relative(path)
    if path not in checksums:
        raise ValueError(f"Missing match file: {relative}")
    return {"path": relative, "sha256": checksums[path]}


def _clip_record(layout: MatchLayout, name: str, checksums: dict[Path, str]) -> dict[str, Any]:
    clip = ClipManifest.load(layout.clip_dir(name))
    root = layout.clip_scene_dir(name)
    index_path = root / "scene.json"
    marker_path = root / "annotation.json"
    with stable_scene_pointers(root):
        index_record = _file_record(layout, index_path, checksums)
        marker_record = _file_record(layout, marker_path, checksums)
        index = json.loads(index_path.read_bytes())
        marker = json.loads(marker_path.read_bytes())
        if index["source"]["clip_id"] != clip.clip_id or marker["clip_id"] != clip.clip_id:
            raise ValueError(f"{clip.clip_id}: scene or completion marker has a different clip ID")
        if document_digest(index["source"]) != index["source_sha256"]:
            raise ValueError(f"{clip.clip_id}: scene source checksum mismatch")
        media = {
            camera: _file_record(layout, clip.media_path(camera), checksums)["sha256"]
            for camera in clip.camera_ids
        }
        if (
            marker["clip_manifest_sha256"] != checksums[clip.manifest_path]
            or marker["media_sha256"] != media
            or {video["camera_id"]: video["sha256"] for video in index["source"]["videos"]} != media
            or {video["camera_id"]: video["path"] for video in index["source"]["videos"]}
            != {camera: layout.relative(clip.media_path(camera)) for camera in clip.camera_ids}
        ):
            raise ValueError(f"{clip.clip_id}: stale scene media or clip metadata")
        archive = resolve_indexed_scene(index, root, file_checksums=checksums)
        if (
            marker["scene_index"] != "scene.json"
            or marker["scene_result"] != archive.relative_to(root).as_posix()
        ):
            raise ValueError(f"{clip.clip_id}: completion marker and scene export disagree")
        config_path = Path(marker["pipeline_config"])
        if config_path.is_absolute() or not (root / config_path).is_relative_to(root / "configs"):
            raise ValueError(f"{clip.clip_id}: pipeline configuration must be in the scene store")
        config = _file_record(layout, root / config_path, checksums)
    return {
        "clip_id": clip.clip_id,
        "clip": _file_record(layout, clip.manifest_path, checksums),
        "scene": index_record,
        "completion": marker_record,
        "config": config,
    }


def _capture(layout: MatchLayout) -> tuple[dict[str, Any], dict[str, str]]:
    snapshot = _file_snapshot(layout)
    checksums = {layout.root / name: dual_sha256(layout.root / name) for name in snapshot}
    registration = _file_record(layout, layout.match_json, checksums)
    match = json.loads(layout.match_json.read_bytes())
    if match.get("match_id") != layout.match_id:
        raise ValueError("Match registration ID disagrees with its directory")
    clips = [_clip_record(layout, name, checksums) for name in layout.clip_names()]
    if not clips:
        raise ValueError("Match inventory requires at least one reconstructed clip")
    if _file_snapshot(layout) != snapshot:
        raise ValueError("Match changed while collecting the manifest")
    document = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "match_id": layout.match_id,
        "match": registration,
        "clips": clips,
    }
    return document, {name: checksums[layout.root / name] for name in snapshot}


def _summary(document: dict[str, Any], checksums: dict[str, str]) -> dict[str, Any]:
    return {
        "match_id": document["match_id"],
        "clips": len(document["clips"]),
        "files": len(checksums),
        "manifest_sha256": checksums["manifest.json"],
    }


def _checksum_text(checksums: dict[str, str]) -> str:
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))


def generate_match_manifest(directory: Path) -> dict[str, Any]:
    validate_match_id(directory.name)
    layout = MatchLayout(directory.resolve(strict=True))
    with match_lock(layout):
        document, checksums = _capture(layout)
        write_json_atomic(layout.manifest_json, document, create_parents=False)
        checksums["manifest.json"] = dual_sha256(layout.manifest_json)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=layout.root, delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(_checksum_text(checksums))
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(layout.checksums)
            sync_directory(layout.root)
        finally:
            temporary.unlink(missing_ok=True)
    return _summary(document, checksums)


def verify_match_manifest(directory: Path) -> dict[str, Any]:
    validate_match_id(directory.name)
    layout = MatchLayout(directory.resolve(strict=True))
    with match_lock(layout, exclusive=False):
        document, checksums = _capture(layout)
        if json.loads(layout.manifest_json.read_bytes()) != document:
            raise ValueError("manifest.json disagrees with the match inventory")
        checksums["manifest.json"] = dual_sha256(layout.manifest_json)
        if layout.checksums.read_text(encoding="utf-8") != _checksum_text(checksums):
            raise ValueError("SHA256SUMS disagrees with the match inventory")
    return _summary(document, checksums)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify"))
    parser.add_argument("match_directory", type=Path)
    args = parser.parse_args()
    command = generate_match_manifest if args.action == "generate" else verify_match_manifest
    try:
        print(json.dumps(command(args.match_directory), sort_keys=True))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
