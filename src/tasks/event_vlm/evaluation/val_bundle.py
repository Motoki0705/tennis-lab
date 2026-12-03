"""Package the pinned validation partition for a private evaluation host."""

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
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.sources import within
from src.utils.io import write_json_atomic

MANIFEST_PATH = f"{VERSION}/manifest.json"


def _val_files(release: Release, root: Path) -> dict[str, str]:
    ref = release.manifest["partitions"]["val"]["examples"]
    files = {f"{VERSION}/{ref['path']}": str(ref["sha256"])}
    for row in release.evaluation("val"):
        media = release.media_root(row, for_training=False).relative_to(root)
        for view in row.window.camera_views:
            path = (media / view.video.path).as_posix()
            if files.setdefault(path, view.video.sha256) != view.video.sha256:
                raise ValueError(f"Conflicting val asset hashes: {path}")
    return files


def _header(path: str, size: int) -> tarfile.TarInfo:
    header = tarfile.TarInfo(path)
    header.size = size
    header.mode = 0o600
    return header


def pack_val(data_root: Path, release_sha256: str, archive: Path) -> dict[str, str]:
    """Copy only verified val bytes and the manifest fields needed to read them."""
    release = Release.load(data_root / VERSION, data_root, release_sha256)
    manifest = {
        key: release.manifest[key] for key in ("schema_version", "version", "inputs")
    }
    manifest["partitions"] = {"val": release.manifest["partitions"]["val"]}
    manifest["source_manifest_sha256"] = release_sha256
    encoded = (json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n").encode()

    with archive.open("xb") as handle, tarfile.open(fileobj=handle, mode="w") as bundle:
        bundle.addfile(_header(MANIFEST_PATH, len(encoded)), io.BytesIO(encoded))
        for relative, expected in sorted(_val_files(release, data_root).items()):
            original = within(data_root, relative)
            verify_file(original, expected)
            with original.open("rb") as media:
                bundle.addfile(_header(relative, original.stat().st_size), media)

    return {
        "source_manifest_sha256": release_sha256,
        "val_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "archive_sha256": sha256_file(archive),
    }


def unpack_val(
    archive: Path, destination: Path, archive_sha256: str, manifest_sha256: str
) -> None:
    """Verify the transport and each val artifact before publishing a new tree."""
    verify_file(archive, archive_sha256)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "val"
        root.mkdir(mode=0o700)
        with tarfile.open(archive, "r:") as bundle:
            members = bundle.getmembers()
            paths = {member.name for member in members}
            if len(paths) != len(members) or any(
                not member.isfile() for member in members
            ):
                raise ValueError("Expected unique regular files in the val bundle")
            bundle.extractall(root, members=members, filter="data")
        release = Release.load(root / VERSION, root, manifest_sha256)
        if release.manifest["partitions"].keys() != {"val"}:
            raise ValueError("Only val may be present in the evaluation bundle")
        files = _val_files(release, root)
        if paths != files.keys() | {MANIFEST_PATH}:
            raise ValueError("Unexpected files in the evaluation bundle")
        for path, digest in files.items():
            verify_file(within(root, path), digest)
        root.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--data-root", type=Path, required=True)
    pack.add_argument("--release-sha256", required=True)
    pack.add_argument("--archive", type=Path, required=True)
    pack.add_argument("--receipt", type=Path, required=True)
    unpack = commands.add_parser("unpack")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--destination", type=Path, required=True)
    unpack.add_argument("--archive-sha256", required=True)
    unpack.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.command == "pack":
        receipt = pack_val(args.data_root, args.release_sha256, args.archive)
        write_json_atomic(args.receipt, receipt)
        print(json.dumps(receipt, sort_keys=True))
    else:
        unpack_val(
            args.archive, args.destination, args.archive_sha256, args.manifest_sha256
        )
        print(
            json.dumps(
                {
                    "archive_sha256": args.archive_sha256,
                    "val_manifest_sha256": args.manifest_sha256,
                }
            )
        )


if __name__ == "__main__":
    main()
