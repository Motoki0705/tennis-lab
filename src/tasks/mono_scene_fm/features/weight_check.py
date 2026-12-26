"""Verify pinned Qwen3 snapshots before reserving the GPU. Never write into HF."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from stat import S_ISREG

from src.tasks.event_vlm.evaluation.model_files import model_snapshot
from src.tennis_scene.analytics.ingest.input_files import (
    file_sha256,
    json_object,
    sha256_value,
)
from src.utils.io import save_json_atomic

from .backbones import QWEN, Backbone, backbone
from .inputs import Row


def record_path(config: Backbone, weight_cache: Path) -> Path:
    return (
        weight_cache / "verified-weights" / f"{config.name}-{config.spec.revision}.json"
    )


def _inventory(root: Path) -> dict[str, Row]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        target = path.resolve(strict=True)
        stat = target.stat()
        if not S_ISREG(stat.st_mode):
            raise ValueError(f"Expected a regular snapshot file: {path}")
        # The login node and the GPU host can use different NFS device numbers.
        files[path.relative_to(root).as_posix()] = dict(
            path=str(target),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            inode=stat.st_ino,
            ctime_ns=stat.st_ctime_ns,
            link=str(path.readlink()) if path.is_symlink() else None,
        )
    return files


def _check_inventory(root: Path, files: dict[str, Row]) -> None:
    live = _inventory(root)
    if live.keys() != files.keys():
        missing = sorted(files.keys() - live.keys())
        extra = sorted(live.keys() - files.keys())
        raise ValueError(f"Qwen snapshot changed: missing={missing}, extra={extra}")
    for name, current in live.items():
        for field, value in current.items():
            if field not in files[name] or files[name][field] != value:
                raise ValueError(f"Qwen snapshot changed: {name} {field}")


def _hash_file(item: tuple[str, Row]) -> str:
    name, info = item
    target = Path(info["path"])
    digest: str = file_sha256(target)
    if info["link"] is not None:
        # The first hop names either the LFS SHA-256 or a Git blob ID.
        # The second hop, if present, uses a hub-wide storage key.
        expected = Path(info["link"]).name
        actual = digest
        if not name.endswith(".safetensors") and re.fullmatch("[0-9a-f]{40}", expected):
            header = f"blob {info['size']}\0".encode()
            with target.open("rb") as stream:
                actual = hashlib.file_digest(
                    stream, lambda: hashlib.sha1(header, usedforsecurity=False)
                ).hexdigest()
        if actual != expected:
            raise ValueError(f"Corrupt HF blob {name}: {actual} != {expected}")
    return digest


def shard_index(config: Backbone, root: Path, files: Row) -> dict[str, str]:
    index: dict[str, str] = json_object(
        (root / "model.safetensors.index.json").read_bytes(), "Qwen weight index"
    )["weight_map"]
    shards = {name for name in files if name.endswith(".safetensors")}
    if (
        set(index.values()) != shards
        or len(shards) != {"q35": 2, "q38": 18}[config.name]
    ):
        raise ValueError("Missing or extra Qwen shards")
    return index


def _checksum(files: dict[str, Row]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def prepare(config: Backbone, cache: Path, weight_cache: Path) -> Path:
    path = record_path(config, weight_cache)
    if path.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Verification records must be outside the HF cache")
    root = model_snapshot(cache, QWEN[config.name])
    files = _inventory(root)
    shard_index(config, root, files)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with ThreadPoolExecutor(max_workers=2) as pool:
        digests = list(pool.map(_hash_file, files.items()))
    # Hashing the 18 shards takes minutes. Refuse a mixed snapshot.
    _check_inventory(root, files)
    for info, digest in zip(files.values(), digests, strict=True):
        info["sha256"] = digest
    record = dict(
        schema_version=1,
        model=config.spec.backbone,
        revision=config.spec.revision,
        git_commit=commit,
        verified_at=datetime.now(UTC).isoformat(),
        files=files,
        files_sha256=_checksum(files),
    )
    save_json_atomic(record, path)
    return path


def verified_snapshot(
    config: Backbone, cache: Path, weight_cache: Path
) -> tuple[Path, dict[str, str], Row]:
    """Only read the local record and stat the HF files. No digest fallback."""
    path = record_path(config, weight_cache)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run prepare_features.sh {config.name}"
        )
    raw = path.read_bytes()
    doc = json_object(raw, str(path))
    if (doc.get("schema_version"), doc.get("model"), doc.get("revision")) != (
        1,
        config.spec.backbone,
        config.spec.revision,
    ):
        raise ValueError(f"Wrong Qwen verification schema, model or revision: {path}")
    files = doc.get("files")
    if (
        not isinstance(files, dict)
        or not doc.get("git_commit")
        or not doc.get("verified_at")
        or doc.get("files_sha256") != _checksum(files)
    ):
        raise ValueError(f"Damaged Qwen verification record: {path}")
    root = model_snapshot(cache, QWEN[config.name])
    _check_inventory(root, files)
    # Preserve the historical model_file_digests default for model identity.
    # Hidden files are still hashed on CPU and checked above.
    digests = {
        name: sha256_value(info["sha256"], name)
        for name, info in files.items()
        if not any(part.startswith(".") for part in Path(name).parts)
    }
    audit = dict(
        git_commit=doc["git_commit"],
        verified_at=doc["verified_at"],
        record_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return root, digests, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["q35", "q38"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weight-cache", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(backbone(args.source), args.cache, args.weight_cache))


if __name__ == "__main__":
    main()
