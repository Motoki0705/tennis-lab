"""Offline staging, input measurement and verification after Drive transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile

from src.tennis_scene.analytics.ingest.input_files import FileRef

from .inputs import (
    INPUT_SHA,
    INPUTS,
    VideoInputs,
    encode,
    processor_from_cache,
    token_info,
)
from .store import check_example, metadata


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
    args = parser.parse_args()
    source = VideoInputs(args.data)
    if args.action == "stage":
        stage(source, args.destination)
    elif args.action == "verify-inputs":
        source.verify()
    elif args.action == "verify-features":
        verify_features(source, args.root, args.digest)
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
