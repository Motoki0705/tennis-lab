"""Verify the complete shared-proxy cache and package it for meiji-ia."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_captures(cache: Path, receipt_sha: str, mesh_sha: str) -> dict[str, str]:
    receipt = cache / "receipt.json"
    if sha256(receipt) != receipt_sha:
        raise ValueError("The capture receipt changed")
    record = json.loads(receipt.read_text())
    views_sha = sha256(cache / "views.json")
    manifest = json.loads((cache / "views.json").read_text())
    views = manifest["views"]
    if (
        record["schema"] != "w2_b00_nht_capture_cache_v1"
        or record["views_sha256"] != views_sha
        or manifest["schema"] != "fixed_weather_views_v1"
        or manifest["mesh_sha256"] != mesh_sha
        or record["capture_view_count"] != len(views)
        or len(views) != 429
    ):
        raise ValueError("Expected the 429-view production cache and approved proxy")
    files = {"receipt.json": receipt_sha, "views.json": views_sha}
    for view in views:
        view_id = view["id"]
        if (
            not re.fullmatch(r"frame_[0-9]+", view_id)
            or (view["width"], view["height"]) != (720, 480)
            or view["files"].keys() != {"rgb", "proxy_z"}
        ):
            raise ValueError(f"Invalid capture {view_id}")
        for key, directory, shape in (
            ("rgb", "rgb", (480, 720, 3)),
            ("proxy_z", "proxy", (480, 720)),
        ):
            expected = f"{directory}/{view_id}.npy"
            pin = view["files"][key]
            path = cache / expected
            if expected in files or pin["path"] != expected or path.is_symlink():
                raise ValueError(f"Ambiguous asset {expected}")
            if sha256(path) != pin["sha256"]:
                raise ValueError(f"Changed asset {expected}")
            raster = np.load(path, mmap_mode="r", allow_pickle=False)
            if raster.shape != shape or raster.dtype != np.float32:
                raise ValueError(f"Invalid raster {expected}")
            files[expected] = pin["sha256"]
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("receipt_sha256")
    parser.add_argument("proxy_sha256")
    parser.add_argument("--package", type=Path)
    args = parser.parse_args()
    files = verified_captures(args.cache, args.receipt_sha256, args.proxy_sha256)
    result = {
        "verified_capture_files": len(files),
        "source_bytes": sum((args.cache / name).stat().st_size for name in files),
        "receipt_sha256": args.receipt_sha256,
        "views_sha256": files["views.json"],
    }
    if args.package is not None:
        out = args.package.resolve()
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix=".sds-capture-") as temporary:
            stage = Path(temporary) / out.name
            stage.mkdir()
            archive = stage / "captures.tar.zst"
            subprocess.run(
                [
                    "tar",
                    "-C",
                    str(args.cache),
                    "--mtime=@0",
                    "--owner=0",
                    "--group=0",
                    "--numeric-owner",
                    "--use-compress-program=zstd -T2 -3",
                    "-cf",
                    str(archive),
                    "--files-from=-",
                ],
                input="\n".join(sorted(files)) + "\n",
                text=True,
                check=True,
            )
            result["archive_bytes"] = archive.stat().st_size
            result["archive_sha256"] = sha256(archive)
            (stage / "source.json").write_text(json.dumps(result, indent=2) + "\n")
            sidecar = out.with_name(out.name + ".files.json")
            with sidecar.open("x") as stream:
                json.dump(
                    {
                        "schema_version": 1,
                        "files": {file.name: sha256(file) for file in stage.iterdir()},
                    },
                    stream,
                    indent=2,
                )
                stream.write("\n")
            stage.rename(out)
            result["sidecar_sha256"] = sha256(sidecar)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
