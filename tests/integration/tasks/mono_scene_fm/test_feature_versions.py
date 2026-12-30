"""Exercise partial publication on NFS, resumption and the actual FM reader."""

import errno
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.mono_scene_fm.features import run, smoke
from src.tasks.mono_scene_fm.features.backbones import backbone, select_rows
from src.tasks.mono_scene_fm.features.inputs import Row, VideoInputs
from src.tasks.mono_scene_fm.features.store import example_key
from src.tasks.mono_scene_fm.features.transfer import verify_features
from src.tasks.mono_scene_fm.generate_dataset import dataset
from src.tasks.mono_scene_fm.training.features import Stream
from src.utils.atomic_rename import AtomicPublicationUnavailableError


class Inputs(VideoInputs):
    def __init__(self) -> None:
        self.rows = [
            dict(
                clip=f"clip_{i:03d}",
                camera=f"cam{c}",
                frames=3,
                split="train" if i < 44 else "val",
            )
            for i in range(55)
            for c in range(4)
        ]
        self.decoded: list[str] = []

    def read(self, row: Row) -> Row:
        return dict(
            frame=np.arange(3),
            pts=np.arange(3) * 3000,
            patch_center_s=np.array([1 / 60, 2 / 30]),
        )

    def decode(self, row: Row, table: Row) -> NDArray[np.uint8]:
        self.decoded.append(example_key(row))
        return np.arange(3, dtype=np.uint8)


def test_probe_resume_and_read_on_nfs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = Inputs()
    cfg = backbone("vjepa")
    cfg = replace(cfg, spec=cfg.spec.model_copy(update={"dim": 2, "grid": (2, 2)}))
    identity = dict(
        **cfg.layout(),
        frozen=dict(trainable=0, training_modules=0),
        model_files_sha256="a" * 64,
    )
    root = tmp_path / "nfs" / cfg.spec.version
    subset = select_rows(source.rows, "subset")
    assert [r["clip"] for r in subset if r["camera"] == "cam0"] == [
        f"clip_{i:03d}" for i in (0, 11, 22, 33, 44, 47, 50, 53)
    ]

    def generate(
        config: Any, model: Any, data: torch.Tensor, report: Row
    ) -> torch.Tensor:
        report["video_tokens"] = 8
        return data[::2, None, None, None].expand(report["shape"]).bfloat16()

    def measured(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, Row]:
        return fn(), dict(seconds=1.0, peak_allocated=2, peak_reserved=3)

    def refuse(source: Path, destination: Path, *, flags: int) -> None:
        raise AtomicPublicationUnavailableError(errno.EINVAL, "no such rename")

    monkeypatch.setattr(dataset, "renameat2", refuse)
    monkeypatch.setenv("LSB_JOBID", "123")
    monkeypatch.setattr(run, "generate", generate)
    monkeypatch.setattr(smoke, "timed", measured)
    probe = run.extract(source, subset, root, cfg, identity, None, None, "subset")
    assert len(probe["examples"]) == 32
    assert not (root / "manifest.json").exists()
    reader = Stream(source, root, cfg.spec, True)
    row = subset[0]
    desc = reader.verify(row, source.read(row))
    assert desc.open()[:, 0, 0, 1].tolist() == [0, 2]
    with pytest.raises(ValueError, match="Incompatible"):
        run.extract(
            source,
            subset,
            root,
            cfg,
            dict(identity, chunk=99),
            None,
            None,
            "subset",
        )
    full = run.extract(source, source.rows, root, cfg, identity, None, None, "all")
    assert desc.open()[:, 0, 0, 1].tolist() == [0, 2]  # including unchanged inode/mtime
    assert len(source.decoded) == len(set(source.decoded)) == 220
    assert full["version_sha256"] == probe["version_sha256"]
    digest = full["manifest_sha256"]
    verify_features(source, root, digest)
    reader = Stream(source, root, cfg.spec, False)
    assert reader.manifest_sha == digest
    path = reader.verify(row, source.read(row)).path
    assert reader.disk.bytes == path.stat().st_size  # all of it, within the limit
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="SHA-256"):
        verify_features(source, root, digest)
    with pytest.raises(ValueError, match="SHA-256"):
        reader.verify(row, source.read(row))
