"""Offline staging, input measurement and verification after Drive transfer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256

from .backbones import select_rows
from .inputs import (
    INPUT_SHA,
    INPUTS,
    VideoInputs,
    encode,
    processor_from_cache,
    token_info,
)
from .store import check_example, example_key, metadata


def _copy_once(path: Path, dest: Path, digest: str) -> None:
    """NFSv3 LINK is exclusive. Publish complete files, never replace prior bytes."""
    if dest.exists():
        FileRef(dest, digest).verify()
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        pending = Path(scratch) / dest.name
        copyfile(path, pending)
        FileRef(pending, digest).verify()
        os.link(pending, dest)


def copy_features(
    source: VideoInputs, origin: Path, target: Path, stage: str, digest: str
) -> int:
    """Explicit XFS to share (or reverse) transfer. The commit marker goes last."""
    complete = stage == "all"
    path = origin / ("manifest.json" if complete else "version.json")
    doc = FileRef(path, digest).read_json()
    identity = doc["identity"]
    if origin.name != target.name or origin.name != identity["version"]:
        raise ValueError("Expected identical feature version names")
    version_sha = doc["version_sha256"] if complete else digest
    version = origin / "version.json"
    if (
        FileRef(version, version_sha).read_json()
        != dict(schema_version=1, input_manifest_sha256=INPUT_SHA, identity=identity)
        or doc["input_manifest_sha256"] != INPUT_SHA
        or doc["schema_version"] != 1
    ):
        raise ValueError("Feature version mismatch")
    _copy_once(version, target / "version.json", version_sha)
    records = []
    for row in select_rows(source.rows, stage):
        key = example_key(row)
        record = check_example(origin, metadata(row, source.read(row), identity))
        for name, sha in (
            ("features.safetensors", record["sha256"]),
            ("meta.json", record["meta_sha256"]),
            ("meta.sha256", file_sha256(origin / key / "meta.sha256")),
        ):
            _copy_once(origin / key / name, target / key / name, sha)
        records.append(record)
    if complete:
        if records != doc["examples"]:
            raise ValueError("Feature manifest does not match the copied examples")
        _copy_once(path, target / path.name, digest)
    return len(records)


def stage(source: VideoInputs, destination: Path) -> None:
    destination.mkdir(parents=True)
    paths = [source.inputs / "manifest.json"]
    for row in source.rows:
        paths.extend((source.inputs / row["file"], source.video(row).path))
    for path in paths:
        target = destination / path.relative_to(source.data)
        target.parent.mkdir(exist_ok=True, parents=True)
        copyfile(path, target)
    VideoInputs(destination).verify()


def verify_features(source: VideoInputs, root: Path, digest: str) -> None:
    doc = FileRef(root / "manifest.json", digest).read_json()
    version = FileRef(root / "version.json", doc["version_sha256"]).read_json()
    if (
        version
        != dict(
            schema_version=1, identity=doc["identity"], input_manifest_sha256=INPUT_SHA
        )
        or doc["input_manifest_sha256"] != INPUT_SHA
    ):
        raise ValueError("Recovered feature version mismatch")
    expected = [
        check_example(root, metadata(row, source.read(row), doc["identity"]))
        for row in source.rows
    ]
    if doc["schema_version"] != 1 or doc["examples"] != expected:
        raise ValueError("Recovered feature manifest mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("stage").add_argument("destination", type=Path)
    commands.add_parser("verify-inputs")
    commands.add_parser("tokens").add_argument("cache", type=Path)
    check = commands.add_parser("verify-features")
    check.add_argument("root", type=Path)
    check.add_argument("digest")
    copy = commands.add_parser("copy-features")
    copy.add_argument("stage", choices=["subset", "extremes", "all"])
    copy.add_argument("origin", type=Path)
    copy.add_argument("target", type=Path)
    copy.add_argument("digest")
    args = parser.parse_args()
    source = VideoInputs(args.data)
    if args.action == "stage":
        stage(source, args.destination)
    elif args.action == "verify-inputs":
        source.verify()
    elif args.action == "verify-features":
        verify_features(source, args.root, args.digest)
    elif args.action == "copy-features":
        n = copy_features(source, args.origin, args.target, args.stage, args.digest)
        print(f"Copied and verified {n} examples")
        return
    else:
        processor = processor_from_cache(args.cache)
        for clip, sizes in (("clip_057", (7, 8, 64, 143)), ("clip_035", (1056,))):
            row = next(
                r for r in source.rows if r["clip"] == clip and r["camera"] == "cam0"
            )
            frames = source.decode(row, source.read(row))
            for n in sizes:
                info = token_info(encode(processor, frames[:n]))
                print(json.dumps(dict(clip=clip, frames=n, **info)))
        return
    print(f"Verified {len(source.rows)} examples using {INPUTS}/manifest.json")


if __name__ == "__main__":
    main()
