"""One source of truth for extraction and training layouts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import prod

from ..configuration.experiments import CONFIGS
from ..configuration.flow import FeatureSpec
from .inputs import EVALUATION_MODEL_SPECS, Row

# Source revisions are git commits, separate from the checkpoint digests.
ENCODERS = {
    "dinov3": (
        "4add255125e6cbf446c6a43c5f3028aa41b63648",
        "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035",
    ),
    "vjepa": (
        "204698b45b3712590f06245fbfba32d3be539812",
        "7aae1a3c7a31d258af9c985388b5d2f20587469380f2e11b54d7876ac8cfe58a",
    ),
    "da3": (
        "41736238f5bced4debf3f2a12375d2466874866d",
        "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64",
    ),
    # https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
    "vjepab": (
        "204698b45b3712590f06245fbfba32d3be539812",
        "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
    ),
}
# Architecture in the official code, and the entry of the checkpoint that its hub loader
# reads. Both are the averaged weights, under the two names that the authors gave them.
VJEPA = {
    "vjepa": ("vit_gigantic_xformers", "target_encoder"),
    "vjepab": ("vit_base", "ema_encoder"),
}
# Bytes, to find a checkpoint without hashing every larger one beside it.
SIZES = {"vjepab": 1_664_223_428}
QWEN = {"q35": "M2", "q38": "M4", "q4": "M5"}
# LM segment in tokens, video window or image batch in frames.
CHUNKS = {
    "q35": 1024,
    "q38": 1024,
    "q4": 1024,
    "dinov3": 16,
    "vjepa": 64,
    "da3": 16,
    "vjepab": 32,
}
# Chosen with ``redraw/windows.py`` before the first grid was stored. See its README.
STRIDES = {"vjepab": 24}


@dataclass(frozen=True)
class Backbone:
    name: str
    spec: FeatureSpec
    chunk: int
    # Frames from one video window to the next. Then every window is a whole one, also
    # the last. Without it they are half a window apart, and the last one is what is left.
    stride: int | None = None

    def layout(self) -> Row:
        layout = dict(
            version=self.spec.version,
            model=self.spec.backbone,
            revision=self.spec.revision,
            dim=self.spec.channels,
            kind=self.spec.kind,
            grid=list(self.spec.grid),
            frame_stride=self.spec.frame_stride,
            chunk=self.chunk,
        )
        return layout if self.stride is None else dict(layout, stride=self.stride)

    def size(self, row: Row) -> int:
        return int(2 * prod(self.spec.shape(row["frames"])))


def backbone(name: str) -> Backbone:
    source = json.loads((CONFIGS / "experiments.json").read_text())["sources"][name]
    if name in ENCODERS:
        revision, _ = ENCODERS[name]
        if source["revision"] not in (None, revision):
            raise ValueError("Encoder code revision disagrees with experiments.json")
        source["revision"] = revision
        if name == "da3" and source["dim"] is None:
            source["dim"] = 2048  # DA3-LARGE-1.1 cat_token=true
    else:
        model = EVALUATION_MODEL_SPECS[QWEN[name]]
        if (source["backbone"], source["revision"]) != (model.repo_id, model.revision):
            raise ValueError("Mismatched Qwen revision")
    spec = FeatureSpec.model_validate_json(json.dumps(source))
    shapes = {
        "dinov3": [2, 28, 48, 1024],
        "vjepa": [1, 28, 48, 1664],
        "vjepab": [1, 28, 48, 768],
        "da3": [2, 32, 54, 2048],
    }
    if name in shapes and spec.shape(2) != shapes[name]:
        raise ValueError("Mismatched encoder layout")
    return Backbone(name, spec, CHUNKS[name], STRIDES.get(name))


def select_rows(rows: list[Row], stage: str) -> list[Row]:
    if stage == "all":
        return rows
    if stage == "subset":
        clips = set()
        for split, step in (("train", 11), ("val", 3)):
            clips.update(
                sorted({r["clip"] for r in rows if r["split"] == split})[::step]
            )
        result = [r for r in rows if r["clip"] in clips]
        if [sum(r["split"] == s for r in result) for s in ("train", "val")] != [16, 16]:
            raise ValueError("Unexpected probe subset")
        return result
    if stage in {"smoke", "extremes"}:
        ordered = sorted(
            (r for r in rows if r["camera"] == "cam0"), key=lambda r: r["frames"]
        )
        return ordered[:2] if stage == "smoke" else [ordered[0], ordered[-1]]
    raise ValueError(f"Unknown extraction stage {stage}")
