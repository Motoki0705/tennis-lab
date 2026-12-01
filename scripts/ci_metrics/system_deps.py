"""Install reviewed Linux binaries without consulting system package repositories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

MANIFEST = Path(__file__).with_name("system-deps.json")


def _command(argv: list[str], *, timeout: int = 20) -> str:
    result = subprocess.run(
        argv, check=True, capture_output=True, text=True, timeout=timeout
    )
    return result.stdout


def read_manifest(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    if (
        data["schema_version"] != 1
        or data["platform"] != f"{platform.system()}-{platform.machine()}"
    ):
        raise ValueError("unsupported system dependency manifest/platform")
    if [row["name"] for row in data["binaries"]] != ["ffmpeg", "rclone"]:
        raise ValueError("manifest must pin exactly ffmpeg and rclone")
    for row in data["binaries"]:
        url = urlparse(row["url"])
        if url.scheme != "https" or url.hostname not in {
            "github.com",
            "downloads.rclone.org",
        }:
            raise ValueError("unapproved binary URL")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) or not row["version"]:
            raise ValueError("missing/invalid version or SHA-256 pin")
        if row["format"] not in {"tar.xz", "zip"}:
            raise ValueError("unsupported archive format")
    return data


def verify_rclone_signature(data: dict[str, Any], root: Path, temporary: Path) -> None:
    """Use an isolated keyring and the reviewed fingerprint, without key discovery."""
    keyring = temporary / "gnupg"
    keyring.mkdir(mode=0o700)
    # A public signature check needs no agent that can outlive the temporary keyring.
    prefix = [
        "gpg", "--homedir", str(keyring), "--batch",
        "--no-auto-key-retrieve", "--no-autostart",
    ]
    _command([*prefix, "--import", str(root / data["rclone_key"])])
    sums = root / data["rclone_sums"]
    plaintext = temporary / "verified-sums"
    status = _command(
        [
            *prefix,
            "--status-fd",
            "1",
            "--output",
            str(plaintext),
            "--decrypt",
            str(sums),
        ]
    )
    if f"[GNUPG:] VALIDSIG {data['rclone_signer']} " not in status:
        raise ValueError("rclone checksum signature does not match the pinned signer")
    rclone = data["binaries"][1]
    expected = f"{rclone['sha256']}  {Path(urlparse(rclone['url']).path).name}"
    if expected not in plaintext.read_text().splitlines():
        raise ValueError("rclone SHA-256 pin differs from signed SHA256SUMS")
    print(f"Verified rclone SHA256SUMS signature: {data['rclone_signer']}", flush=True)


@contextmanager
def _open_verified(archive: Path, expected: str) -> Iterator[BinaryIO]:
    fd = os.open(archive, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"cache archive is not a regular file: {archive.name}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(
                f"SHA-256 mismatch: {archive.name}: expected {expected}, got {digest}"
            )
        stream.seek(0)
        yield stream


@contextmanager
def _cached_archive(archive: Path, url: str, expected: str) -> Iterator[BinaryIO]:
    if archive.is_symlink():
        raise ValueError(f"cache archive is a symlink: {archive.name}")
    if archive.exists():
        print(f"Revalidating cached archive: {archive.name}", flush=True)
        with _open_verified(archive, expected) as stream:
            yield stream
        return

    fd, temporary = tempfile.mkstemp(
        prefix=f".{archive.name}.", suffix=".part", dir=archive.parent
    )
    os.close(fd)
    downloaded = Path(temporary)
    try:
        _command(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "0",
                "--connect-timeout",
                "15",
                "--max-time",
                "180",
                "--output",
                str(downloaded),
                url,
            ],
            timeout=190,
        )
        with _open_verified(downloaded, expected) as stream:
            if archive.is_symlink():
                raise ValueError(f"cache archive is a symlink: {archive.name}")
            # A same-directory rename publishes the completed archive without
            # opening the destination. Extract through the verified descriptor.
            downloaded.replace(archive)
            yield stream
    finally:
        downloaded.unlink(missing_ok=True)


def install(manifest: Path, cache: Path, output: Path) -> None:
    started = time.monotonic()
    data = read_manifest(manifest)
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as work:
        temporary = Path(work)
        verify_rclone_signature(data, manifest.parent, temporary)
        staged = temporary / "bin"
        staged.mkdir()
        for row in data["binaries"]:
            name = Path(urlparse(row["url"]).path).name
            archive = cache / name
            print(f"Pinned {row['name']} {row['version']}: {row['url']}", flush=True)
            binary = staged / row["name"]
            # Extract only explicitly named regular binaries, never paths, links or archive
            # metadata. ffprobe is paired with the pinned ffmpeg build, never taken from PATH.
            with _cached_archive(archive, row["url"], row["sha256"]) as stream:
                if row["format"] == "tar.xz":
                    if row["name"] != "ffmpeg" or not row["member"].endswith("/bin/ffmpeg"):
                        raise ValueError("unexpected ffmpeg archive member path")
                    members = {
                        "ffmpeg": row["member"],
                        "ffprobe": row["member"].removesuffix("ffmpeg") + "ffprobe",
                    }
                    with tarfile.open(fileobj=stream, mode="r:xz") as tar:
                        for member_name, archive_path in members.items():
                            member = tar.getmember(archive_path)
                            if not member.isfile():
                                raise ValueError(
                                    f"{member_name} archive member is not a regular file"
                                )
                            source = tar.extractfile(member)
                            assert source is not None
                            destination = staged / member_name
                            with source, destination.open("wb") as stream_out:
                                shutil.copyfileobj(source, stream_out)
                            destination.chmod(0o755)
                else:
                    with zipfile.ZipFile(stream) as zipped:
                        binary.write_bytes(zipped.read(row["member"]))
                    binary.chmod(0o755)
            version = _command(
                [str(binary), "-version" if row["name"] == "ffmpeg" else "version"]
            )
            expected = (
                f"ffmpeg version {row['version']} "
                if row["name"] == "ffmpeg"
                else f"rclone {row['version']}\n"
            )
            if not version.startswith(expected):
                raise ValueError(
                    f"unexpected {row['name']} version: {version.splitlines()[:1]}"
                )
            print(version.splitlines()[0], flush=True)
            if row["name"] == "ffmpeg":
                probe_version = _command([str(staged / "ffprobe"), "-version"])
                if not probe_version.startswith(f"ffprobe version {row['version']} "):
                    raise ValueError(
                        f"unexpected ffprobe version: {probe_version.splitlines()[:1]}"
                    )
                print(probe_version.splitlines()[0], flush=True)
            if row["name"] == "ffmpeg" and not re.search(
                r"\blibx264\b", _command([str(binary), "-encoders"])
            ):
                raise ValueError("pinned ffmpeg does not provide libx264")
        destination = output / "bin"
        if destination.exists():
            shutil.rmtree(destination)
        staged.rename(destination)
    if github_path := os.environ.get("GITHUB_PATH"):
        with Path(github_path).open("a") as stream:
            print((output / "bin").resolve(), file=stream)
    print(
        f"System dependency preparation: {time.monotonic() - started:.3f}s; PATH={(output / 'bin').resolve()}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--cache", type=Path, default=Path(".ci-system-deps-cache"))
    parser.add_argument("--output", type=Path, default=Path(".ci-system-deps"))
    args = parser.parse_args()
    try:
        install(args.manifest.resolve(), args.cache.resolve(), args.output.resolve())
    except (
        OSError,
        ValueError,
        KeyError,
        tarfile.TarError,
        zipfile.BadZipFile,
        subprocess.SubprocessError,
    ) as error:
        detail = (
            error.stderr.strip()
            if isinstance(error, subprocess.CalledProcessError) and error.stderr
            else str(error)
        )
        print(f"::error::System dependency preparation failed: {detail}", flush=True)
        return (
            error.returncode if isinstance(error, subprocess.CalledProcessError) else 1
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
