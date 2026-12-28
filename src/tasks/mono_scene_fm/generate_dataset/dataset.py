"""Immutable per-stage manifests. No teacher arrays are read by the input stage."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.atomic_rename import RENAME_NOREPLACE, renameat2
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from .inputs import CAMERAS, STEP, Arrays, calibration, display_pts, timetable
from .source import EXCLUDED, MATCH_SHA, SPLIT_SHA, Clip, Match


def provenance(version: str) -> dict[str, Any]:
    commit = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    package = Path(__file__).parent.parent
    code = {
        str(path.relative_to(package)): file_sha256(path)
        for pattern in ("*.py", "*.yaml")
        for path in sorted(package.rglob(pattern))
    }
    return dict(
        schema_version=1,
        version=version,
        commit=commit,
        code_sha256=code,
        excluded_train=EXCLUDED,
        source_sha256={"evaluation/splits.json": SPLIT_SHA, "manifest.json": MATCH_SHA},
    )


def _place(pending: Path, target: Path, *, file: bool, shared: bool) -> None:
    """Give a complete stage its name. Each branch fails if the name holds anything."""
    if not shared:
        renameat2(pending, target, flags=RENAME_NOREPLACE)
    elif file:
        os.link(pending, target)
    else:
        os.rename(pending, target)


@contextmanager
def publish(
    directory: Path, *, file: bool = False, shared: bool = False
) -> Iterator[Path]:
    """Publish only complete stages. Never overlay an earlier dataset.

    A disk without the atomic rename, such as NFS, stops here and not after the work,
    unless the caller asks for ``shared``. There a file gets its name by a hard link and
    a directory by a plain rename, which refuses a directory that is not empty.
    """
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory.parent) as parent:
        probe = Path(parent) / "probe"
        probe.mkdir()
        _place(probe, probe.with_name("renamed"), file=False, shared=shared)
        probe.with_name("renamed").rmdir()
        pending = Path(parent) / directory.name
        if not file:
            pending.mkdir()
        yield pending
        _place(pending, directory, file=file, shared=shared)


def example_name(clip: str, camera: str) -> str:
    return f"{clip}-{camera}.npz"


def counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result = {}
    for split in ("train", "val"):
        samples = [r for r in rows if r["split"] == split]
        result[split] = dict(
            clips=len({r["clip"] for r in samples}),
            examples=len(samples),
            frames=sum(r["frames"] for r in samples),
        )
    return result


def generate_inputs(match: Match, dataset: Path) -> dict[str, Any]:
    manifest = provenance(dataset.name)
    hashes = manifest["source_sha256"]
    rows = []
    with publish(dataset / "inputs") as directory:
        for name in match.selected:
            clip = match.clip(name)
            hashes.update(clip.hashes)
            for camera in CAMERAS:
                video = clip.video(camera)
                media = match.layout.relative(video.path)
                hashes[media] = video.sha256
                times = timetable(display_pts(video.verify(), clip.count))
                path = directory / example_name(name, camera)
                np.savez(path, **times, **calibration(clip.camera(camera)))
                rows.append(
                    dict(
                        clip=name,
                        camera=camera,
                        split=clip.split,
                        media=media,
                        file=path.name,
                        sha256=file_sha256(path),
                        frames=len(times["k"]),
                        num_frames=clip.count,
                    )
                )
        summary = counts(rows)
        save_json(
            {**manifest, "counts": summary, "examples": rows},
            directory / "manifest.json",
        )
    return summary


def load_input(directory: Path, row: dict[str, Any]) -> Arrays:
    """A feature worker only needs inputs/ and its own manifest row."""
    if (
        row["split"] not in ("train", "val")
        or row["camera"] not in CAMERAS
        or (row["file"] != example_name(row["clip"], row["camera"]))
    ):
        raise ValueError("Unexpected input record")
    ref = FileRef.from_manifest(
        directory, {"path": row["file"], "sha256": row["sha256"]}
    )
    with np.load(ref.verify(), allow_pickle=False) as archive:
        return dict(archive)


class Inputs:
    def __init__(self, match: Match, dataset: Path):
        self.root = dataset / "inputs"
        path = self.root / "manifest.json"
        raw = path.read_bytes()
        self.sha256 = sha256(raw).hexdigest()
        doc = json_object(raw, "inputs")
        self.hashes: dict[str, str] = doc["source_sha256"]
        self.rows = {(r["clip"], r["camera"]): r for r in doc["examples"]}
        if (
            doc["schema_version"] != 1
            or doc["version"] != dataset.name
            or self.hashes["evaluation/splits.json"] != SPLIT_SHA
            or self.hashes["manifest.json"] != MATCH_SHA
            or len(self.rows) != len(doc["examples"])
            or set(self.rows) != {(n, c) for n in match.selected for c in CAMERAS}
            or any(r["split"] != match.selected[n] for (n, _), r in self.rows.items())
        ):
            raise ValueError("Input manifest disagrees with selected clips")

    def load(self, clip: Clip, camera: str) -> Arrays:
        row = self.rows[clip.name, camera]
        if (
            row["file"] != example_name(clip.name, camera)
            or row["num_frames"] != clip.count
            or row["media"]
            != clip.index["source"]["videos"][CAMERAS.index(camera)]["path"]
            or self.hashes[row["media"]] != clip.video(camera).sha256
            or not clip.hashes.items() <= self.hashes.items()
        ):
            raise ValueError(f"{clip.name}/{camera}: input source mismatch")
        arrays = load_input(self.root, row)
        pts = arrays["pts"][0] + STEP * np.arange(clip.count, dtype=np.int64)
        expected = {**timetable(pts), **calibration(clip.camera(camera))}
        if (
            set(arrays) != set(expected)
            or row["frames"] != len(expected["k"])
            or any(
                value.dtype != arrays[key].dtype
                or not np.array_equal(value, arrays[key])
                for key, value in expected.items()
            )
        ):
            raise ValueError(f"{clip.name}/{camera}: invalid timetable or calibration")
        return arrays
