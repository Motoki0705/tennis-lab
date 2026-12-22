"""Validate every feature stream against the same immutable single-view rows."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import (
    file_sha256,
    json_object,
    sha256_value,
)

from ..configuration.flow import FeatureSpec
from ..features.inputs import INPUT_SHA, MODEL, REVISION, Row, VideoInputs
from ..features.runtime import MODEL_SHA
from ..features.store import check_example, example_key, metadata
from ..generate_dataset.inputs import Arrays


class Stream:
    def __init__(
        self, source: VideoInputs, root: Path, spec: FeatureSpec | None, smoke: bool
    ):
        self.root = root
        self.smoke = smoke
        path = root / "version.json"
        version = json_object(path.read_bytes(), "features")
        identity = self.identity = version["identity"]
        self.dim = 2048 if spec is None else spec.dim
        model = MODEL if spec is None else spec.backbone
        revision = REVISION if spec is None else spec.revision
        if (
            version["schema_version"] != 1
            or version["input_manifest_sha256"] != INPUT_SHA
            or identity["version"] != root.name
            or (spec is not None and root.name != spec.version)
            or identity["revision"] != revision
            or identity["model"] != model
            or identity["frozen"]["trainable"] != 0
            or identity["frozen"]["training_modules"] != 0
        ):
            raise ValueError(f"{root}: incompatible feature version, backbone or input")
        digest = sha256_value(identity["model_files_sha256"], model)
        if (
            model == MODEL
            and (spec is None or spec.kind == "lm")
            and digest != MODEL_SHA
        ):
            raise ValueError("Qwen4 snapshot SHA-256 mismatch")
        self.version_sha = file_sha256(path)
        self.manifest_sha = None
        self.checked: dict[str, str] = {}
        self.records: dict[str, Row] = {}
        if not smoke:
            path = root / "manifest.json"
            doc = json_object(path.read_bytes(), "features manifest")
            if (
                doc["schema_version"] != 1
                or doc["input_manifest_sha256"] != INPUT_SHA
                or doc["identity"] != identity
                or doc["version_sha256"] != self.version_sha
                or [example_key(r) for r in doc["examples"]]
                != [example_key(r) for r in source.rows]
                or any(
                    record["shape"] != [(row["frames"] + 1) // 2, 14, 24, self.dim]
                    for row, record in zip(source.rows, doc["examples"], strict=True)
                )
            ):
                raise ValueError(
                    f"{root}: feature manifest disagrees with input, version or dimensions"
                )
            self.manifest_sha = file_sha256(path)
            self.records = {example_key(r): r for r in doc["examples"]}

    def read(self, row: Row, table: Arrays) -> Tensor:
        key = example_key(row)
        expected = metadata(row, table, self.identity)
        expected["shape"] = [(row["frames"] + 1) // 2, 14, 24, self.dim]
        # check_example compares the complete input row, frame, PTS, patch
        # centres and tensor shape to the same table for each modality.
        record = check_example(self.root, expected)
        if not self.smoke and self.records[key] != record:
            raise ValueError(f"{self.root}/{key}: feature record mismatch")
        self.checked[key] = record["meta_sha256"]
        grid = load_file(self.root / record["file"], device="cpu", backend="mmap")[
            "features"
        ]
        if list(grid.shape) != expected["shape"] or grid.dtype != torch.bfloat16:
            raise ValueError("Feature tensor changed after verification")
        return grid

    def provenance(self) -> Row:
        return dict(
            features=self.identity["version"],
            revision=self.identity["revision"],
            version_sha256=self.version_sha,
            feature_manifest_sha256=self.manifest_sha,
            feature_metadata_sha256=self.checked,
        )
