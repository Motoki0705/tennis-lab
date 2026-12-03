"""Verify and transport the training partition of the pinned SFT release."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.event_vlm.sft import VERSION
from src.tasks.event_vlm.sft.chat import Example
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.sources import within
from src.utils.io import write_json_atomic

SOURCE_SHA256 = "6676ad3a2b895449a1b8f2e04b1531caec91eafe3d0b101063b5c0c13629c285"
TRAIN_COUNT = 3349
MANIFEST_PATH = f"{VERSION}/manifest.json"


def training_rows(release: Release) -> list[Example]:
    rows: list[Example] = release.training("a1")
    if (
        len({row.candidate.candidate_id for row in rows}) != len(rows)
        or len(rows) != TRAIN_COUNT
    ):
        raise ValueError(f"Expected {TRAIN_COUNT} distinct train candidates")
    return rows


def load_train_release(data_root: Path, manifest_sha256: str) -> Release:
    release = Release.load(data_root / VERSION, data_root, manifest_sha256)
    if (
        release.manifest["partitions"].keys() != {"train"}
        or release.manifest.get("source_manifest_sha256") != SOURCE_SHA256
    ):
        raise ValueError("Expected a train-only projection of the pinned SFT release")
    return release


def _train_files(release: Release, root: Path) -> dict[str, str]:
    ref = release.manifest["partitions"]["train"]["examples"]
    files = {f"{VERSION}/{ref['path']}": str(ref["sha256"])}
    for row in training_rows(release):
        media = release.media_root(row, for_training=True).relative_to(root)
        for view in row.window.camera_views:
            path = (media / view.video.path).as_posix()
            if files.setdefault(path, view.video.sha256) != view.video.sha256:
                raise ValueError(f"Conflicting train asset hashes: {path}")
    return files


def _tar_header(path: str, size: int) -> tarfile.TarInfo:
    header = tarfile.TarInfo(path)
    header.size = size
    header.mode = 0o600
    return header


def pack_train(data_root: Path, destination: Path) -> dict[str, str | int]:
    """Publish a tar, receipt and Drive sidecar after verifying the source files."""
    if destination.exists():
        raise FileExistsError(destination)
    release = Release.load(data_root / VERSION, data_root, SOURCE_SHA256)
    files = _train_files(release, data_root)
    manifest = {
        key: release.manifest[key] for key in ("schema_version", "version", "inputs")
    }
    manifest["partitions"] = {"train": release.manifest["partitions"]["train"]}
    manifest["source_manifest_sha256"] = SOURCE_SHA256
    encoded = (json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n").encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "train"
        payload = stage / "bundle"
        payload.mkdir(mode=0o700, parents=True)
        archive = payload / "train.tar"
        with tarfile.open(archive, "w:") as bundle:
            bundle.addfile(
                _tar_header(MANIFEST_PATH, len(encoded)), io.BytesIO(encoded)
            )
            for relative, expected in sorted(files.items()):
                original = within(data_root, relative)
                verify_file(original, expected)
                with original.open("rb") as media:
                    bundle.addfile(
                        _tar_header(relative, original.stat().st_size), media
                    )
        receipt: dict[str, str | int] = {
            "source_manifest_sha256": SOURCE_SHA256,
            "train_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
            "archive_sha256": sha256_file(archive),
            "archive_bytes": archive.stat().st_size,
            "candidate_count": TRAIN_COUNT,
            "media_file_count": len(files) - 1,
        }
        receipt_path = payload / "receipt.json"
        write_json_atomic(receipt_path, receipt)
        write_json_atomic(
            stage / "files.json",
            {
                "schema_version": 1,
                "files": {
                    archive.name: receipt["archive_sha256"],
                    receipt_path.name: sha256_file(receipt_path),
                },
            },
        )
        stage.rename(destination)
    return receipt


def unpack_train(
    archive: Path, destination: Path, archive_sha256: str, manifest_sha256: str
) -> None:
    """Expose the verified train-only tree after all members agree with the release."""
    if destination.exists():
        raise FileExistsError(destination)
    verify_file(archive, archive_sha256)
    with TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "train"
        root.mkdir(mode=0o700)
        with tarfile.open(archive, "r:") as bundle:
            members = bundle.getmembers()
            paths = {member.name for member in members}
            if len(paths) != len(members) or any(
                not member.isfile() for member in members
            ):
                raise ValueError("Expected unique regular files in the train bundle")
            bundle.extractall(root, members=members, filter="data")
        release = load_train_release(root, manifest_sha256)
        files = _train_files(release, root)
        if paths != files.keys() | {MANIFEST_PATH}:
            raise ValueError("Unexpected files in the train bundle")
        for path, digest in files.items():
            verify_file(within(root, path), digest)
        root.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    pack = subcommands.add_parser("pack")
    pack.add_argument("--data-root", required=True, type=Path)
    pack.add_argument("--output", required=True, type=Path)
    unpack = subcommands.add_parser("unpack")
    unpack.add_argument("--archive", required=True, type=Path)
    unpack.add_argument("--destination", required=True, type=Path)
    unpack.add_argument("--archive-sha256", required=True)
    unpack.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.command == "pack":
        print(json.dumps(pack_train(args.data_root, args.output), sort_keys=True))
    else:
        unpack_train(
            args.archive, args.destination, args.archive_sha256, args.manifest_sha256
        )


if __name__ == "__main__":
    main()
