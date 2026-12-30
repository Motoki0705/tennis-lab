"""Verified Web tables and V-JEPA grids, beside the supervised match dataset."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import json_object

from ..configuration.flow import FeatureSpec, FlowConfig
from ..features.inputs import Row
from ..features.paths import shared_feature_directory
from ..generate_dataset.inputs import Arrays
from ..training.data import Dataset
from ..training.features import GridFile, Stream
from ..training.web_2d import MixedDataset, WebExample
from .store import FEATURES, VERSION, WebInputs


@dataclass(frozen=True)
class WebClip:
    row: Row
    table: Arrays
    files: tuple[GridFile, ...]


@dataclass(frozen=True)
class VerifiedWeb:
    """One split. Only descriptors and small tables travel to spawned workers."""

    source: WebInputs
    clips: list[WebClip]
    features: Row

    @property
    def train(self) -> list[WebClip]:
        """The interface of VerifiedDataset that packs grids into shared memory."""
        if any(c.row["split"] != "train" for c in self.clips):
            raise ValueError("Only Web train clips may enter the training storage")
        return self.clips

    def train_sizes(self) -> list[int]:
        return [torch.Size(c.files[0].shape).numel() for c in self.train]

    def open(self, storage: Tensor | None = None) -> tuple[WebExample, ...]:
        if storage is None:
            grids = [c.files[0].open() for c in self.clips]
        else:
            views = storage.split(self.train_sizes())
            grids = [
                v.view(c.files[0].shape) for c, v in zip(self.clips, views, strict=True)
            ]
        return tuple(
            self.source.example(c.row, c.table, grid)
            for c, grid in zip(self.clips, grids, strict=True)
        )

    def mix(self, data: Dataset, storage: Tensor | None = None) -> MixedDataset:
        return MixedDataset(
            **{f.name: getattr(data, f.name) for f in fields(Dataset)},
            web_train=self.open(storage),
            web_manifest_sha256=self.source.manifest_sha,
            web_features=self.features,
        )


def same_backbone(web: Row, match: Row) -> None:
    """Both domains need one encoder: checkpoint, code, layout, windows and runtime."""
    ignored = {"version", "git_commit"}
    keys = (web.keys() | match.keys()) - ignored
    different = sorted(k for k in keys if web.get(k) != match.get(k))
    if different:
        raise ValueError(f"Web and match features differ in {different}")


def feature_identity(root: Path) -> Row:
    version = json_object((root / "version.json").read_bytes(), "features")
    identity: Row = version["identity"]
    return identity


def verify_web(
    source: WebInputs, root: Path, match: Path, spec: FeatureSpec, split: str
) -> VerifiedWeb:
    stream = Stream(
        source, root, spec.model_copy(update=dict(version=FEATURES)), smoke=False
    )
    same_backbone(stream.identity, feature_identity(match))
    clips = []
    for row in source.split(split):
        table = source.read(row)
        clips.append(WebClip(row, table, (stream.verify(row, table),)))
    if not clips:
        raise ValueError(f"No Web {split} clips")
    # The manifest fixes every example, whichever split this process has read.
    features = stream.provenance()
    del features["feature_metadata_sha256"]
    return VerifiedWeb(source, clips, features)


def load_web(cfg: FlowConfig, split: str) -> VerifiedWeb:
    (spec,) = cfg.features
    data = Path("/hpc_share") / os.environ["USER"] / "data/mono_scene_fm"
    return verify_web(
        WebInputs(data / VERSION),
        shared_feature_directory(FEATURES),
        shared_feature_directory(spec.version),
        spec,
        split,
    )
