"""CPU preflight for the fixed B00 full-shape SDS probe."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from prepare_inputs import SCENE_SHA, read_pin

from src.synthetic_data_generation.dataset.court.assets import file_sha256

CACHE_SCHEMA = "w2_b00_nht_capture_cache_v1"
TRACK_SHA = {
    "rain": "35fff087cff00362b15870f8449310720e067147a40a754d779c1f486951ebfb",
    "fog": "2550499eb482b4d196c7941c9013048b63ca6cc7bc502490658bdb12d91344b0",
}
EMBEDDING_SHA = {
    "rain": "1db663c548ab95bad89b1cfe68d5f050173145cb1d1a5ec52be7e7178b273710",
    "fog": "0a55c4cdad24323696edebf4cc80a82ab767e104746ff3b1c637258b2ddf464c",
}


def checked_views(cache: Path, receipt_sha: str) -> Path:
    receipt = json.loads(read_pin(cache / "receipt.json", receipt_sha).read_text())
    if (
        receipt["schema"] != CACHE_SCHEMA
        or receipt["capture_view_count"] != 4
        or receipt["calibration_view_count"] != 32
    ):
        raise ValueError("Expected a complete B00 diagnostic capture cache")
    read_pin(cache / "qa-reference" / "manifest.json", receipt["qa_reference_sha256"])
    return read_pin(cache / "views.json", receipt["views_sha256"])


def preflight(
    inputs: Path, views_path: Path, effect: str, clip: int, results: Path
) -> None:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from weather_camera import read_views
    from weather_io import MODEL_ID, MODEL_REVISION, Tracks, fixed_config
    from weather_optimize import NEGATIVE_PROMPT

    if (results / f"sds-full-{effect}.pth").exists() or not os.access(results, os.W_OK):
        raise ValueError(
            "SDS smoke needs a writable output directory and a fresh checkpoint"
        )
    source = json.loads((inputs / "source.json").read_text())
    if (source["schema"], source["clip_start"], source["frames"]) != (
        "w2_b00_late_fixture_v1",
        clip,
        9,
    ):
        raise ValueError("Expected the registered B00 9-frame clip")
    config_path = read_pin(inputs / f"{effect}.json", source["config_sha256"][effect])
    config, _ = fixed_config(config_path)
    track = Tracks(inputs / f"mpm-{effect}")
    manifest, views = read_views(views_path)
    if (
        config["effect"] != effect
        or track.sha != TRACK_SHA[effect]
        or track.manifest["config_sha256"] != file_sha256(config_path)
        or track.manifest["seed"] != 42
        or track.manifest["mesh_sha256"] != source["proxy_sha256"]
        or manifest["mesh_sha256"] != source["proxy_sha256"]
        or manifest["scene_manifest_sha256"] != SCENE_SHA
        or len(views) != 4
        or clip + 9 != track.count
    ):
        raise ValueError("Mismatched B00 scene cache, weather config or frozen tracks")
    for view in views:
        if (view.width, view.height) != (720, 480):
            raise ValueError(f"Expected 720x480 for {view.id}")
        view.background("cpu")
        view.tensors("cpu")
    for tick in range(clip, clip + 9):
        data = track.get_moving_data(tick)
        if not np.isfinite(data["velocity"]).all() or not np.any(data["velocity"]):
            raise ValueError(f"Invalid motion in B00 tick {tick}")
    embeddings = torch.load(
        read_pin(results / f"{effect}-t5.pth", EMBEDDING_SHA[effect]),
        map_location="cpu",
        weights_only=True,
    )
    prompt = config["optimization"]["prompt_template"].format(
        scene_description="outdoor tennis court"
    )
    if embeddings["key"] != {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "prompt": prompt,
        "negative_prompt": NEGATIVE_PROMPT,
    }:
        raise ValueError("T5 cache does not match the pinned model and prompt")
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    print(
        json.dumps(
            {
                "event": "b00_sds_preflight",
                "effect": effect,
                "views_sha256": file_sha256(views_path),
                "tracks_sha256": track.sha,
                "embedding_sha256": EMBEDDING_SHA[effect],
                "frames": 9,
                "width": 720,
                "height": 480,
                "clip_start": clip,
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("receipt_sha256")
    parser.add_argument("--preflight", nargs=3, metavar=("EFFECT", "TICK", "RESULTS"))
    args = parser.parse_args()
    views_path = checked_views(args.inputs / "sds-inputs", args.receipt_sha256)
    if args.preflight:
        effect, clip, results = args.preflight
        if effect not in TRACK_SHA:
            parser.error("EFFECT must be rain or fog")
        preflight(args.inputs, views_path, effect, int(clip), Path(results))


if __name__ == "__main__":
    main()
