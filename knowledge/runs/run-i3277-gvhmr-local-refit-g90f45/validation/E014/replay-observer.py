"""Collect frozen array hashes and refit diagnostics around the fixed validation CLI."""

import hashlib
import json
import sys
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.tennis_scene.evaluation.body_placement.__main__ import main
from src.tennis_scene.multiview_scene.recipe import TrackedScene
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementModule


def array_digests(value, by_player_frame):
    contiguous = np.ascontiguousarray(value)
    assert not contiguous.dtype.hasobject
    if not by_player_frame:
        return np.frombuffer(hashlib.sha256(contiguous).digest(), dtype=np.uint8)
    row_count = value.shape[0] * value.shape[1]
    stride = contiguous.nbytes // row_count
    raw = memoryview(contiguous).cast("B")
    hashes = b"".join(
        hashlib.sha256(raw[offset : offset + stride]).digest()
        for offset in range(0, contiguous.nbytes, stride)
    )
    return np.frombuffer(hashes, dtype=np.uint8).reshape(*value.shape[:2], 32)


def capture(destination, value, shape, kind):
    digests, inventory = {}, {}
    for field in fields(value):
        key = field.name
        array = getattr(value, key)
        if not isinstance(array, np.ndarray):
            continue
        by_player_frame = array.shape[:2] == shape and (
            key != "betas"
            if kind == "placement"
            else key.startswith(("player_", "smpl_", "gvhmr_aligned_"))
        )
        digests[key] = array_digests(array, by_player_frame)
        inventory[key] = {
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "by_player_frame": by_player_frame,
        }
    np.savez_compressed(destination.with_suffix(".npz"), **digests)
    destination.with_suffix(".json").write_text(json.dumps(inventory, indent=2) + "\n")


def observe(destination, arguments):
    assert arguments[:3] == ["replay", "--split", "val"]
    for subdirectory in ("placement", "scene", "refits"):
        (destination / subdirectory).mkdir()
    original_placement = BodyPlacementModule.process_with_models
    original_scene = TrackedScene.process

    def place(component, inputs, models):
        result = original_placement(component, inputs, models)
        placed = result.players
        assert placed is not None
        clip = Path(inputs.source.clip_id).name
        capture(
            destination / "placement" / clip,
            placed,
            placed.smpl_valid.shape,
            "placement",
        )
        diagnostics = placed.diagnostics
        records = {
            "clip_id": inputs.source.clip_id,
            "reprojection_px": component.reprojection_px
            * inputs.source.pixel_threshold_scale,
            "config": diagnostics["config"],
            "players": {
                identity: info.get("gvhmr_flip_refits", [])
                for identity, info in diagnostics["players"].items()
            },
        }
        (destination / "refits" / f"{clip}.json").write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n"
        )
        return result

    def assemble(component, inputs):
        result = original_scene(component, inputs)
        clip = Path(inputs.source.clip_id).name
        capture(destination / "scene" / clip, result, result.player_yaw.shape, "scene")
        return result

    with (
        patch.object(BodyPlacementModule, "process_with_models", place),
        patch.object(TrackedScene, "process", assemble),
    ):
        main(arguments)


if __name__ == "__main__":
    observe(Path(sys.argv[1]).resolve(strict=True), sys.argv[2:])
