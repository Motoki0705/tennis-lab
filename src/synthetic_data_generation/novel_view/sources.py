"""Load the pre-staged source archives used on Colab without a live GitHub fetch."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path

SEVA_COMMIT = "fe19948e9b7bea261ab2db780a59656131404a83"
VIEWNEXT_COMMIT = "15568e71b1a188d24212b555874e6ac6c6a45182"


def extract_archive(archive: Path, destination: Path, digest: str, commit: str) -> None:
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Wrong SHA-256 for {archive.name}")
        stream.seek(0)
        observed = subprocess.check_output(
            ["git", "get-tar-commit-id"], stdin=stream, text=True
        ).strip()
        if observed != commit:
            raise ValueError(f"Wrong Git commit for {archive.name}")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as package:
            destination.mkdir(exist_ok=False)
            package.extractall(destination, filter="data")


def unpack(work: Path) -> None:
    sources = work / "sources"
    extract_archive(
        sources / f"SEVA-{SEVA_COMMIT[:8]}.tar",
        work / "upstream",
        "670cf45b707b8a0e7f52e1b87e58240f6277776e80579b20326267033f8e8e8c",
        SEVA_COMMIT,
    )
    extract_archive(
        sources / f"ViewNext-cameras-{VIEWNEXT_COMMIT[:8]}.tar",
        work / "viewnext",
        "6bc25df22fdae742d07c3d03f2b9b63c255968aa3c3a89450c9f27209fb0bdb1",
        VIEWNEXT_COMMIT,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    unpack(parser.parse_args().work)
