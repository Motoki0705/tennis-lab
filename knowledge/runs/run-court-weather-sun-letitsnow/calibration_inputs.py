"""Verify the four MPM receipts and prepare the frozen W2 calibration inputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from frozen_views import IMAGE_SIZE, FrozenViews
from prepare_inputs import VIEW_SHA
from shard_adapter import compose_jpeg, file_pin, file_sha256


def verify_tracks(
    directory: Path, manifest_sha: str, expected: dict[str, Any], last_qa_tick: int
) -> dict[str, Any]:
    manifest = directory / "manifest.json"
    if file_sha256(manifest) != manifest_sha:
        raise ValueError(f"Changed track manifest for {directory.name}")
    data = json.loads(manifest.read_text())
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected track metadata for {directory.name}")
    ticks = data["ticks"]
    if len(ticks) != 500 or not 0 <= last_qa_tick < len(ticks):
        raise ValueError(f"Invalid tick inventory for {directory.name}")
    paths = [directory / f"{tick:06d}.npy" for tick in range(len(ticks))]
    if set(directory.glob("*.npy")) != set(paths):
        raise ValueError(f"Missing or extra track files in {directory.name}")
    for path, tick in zip(paths, ticks, strict=True):
        if path.stat().st_size != tick["bytes"] or file_sha256(path) != tick["sha256"]:
            raise ValueError(f"Changed track file {path}")
    return {
        "manifest_sha256": manifest_sha,
        "seed": data["seed"],
        "files_hashed": len(ticks),
        "track_bytes": sum(tick["bytes"] for tick in ticks),
        "peak_active": max(tick["active"] for tick in ticks),
        "last_qa_tick": last_qa_tick,
    }


def prepare(args: argparse.Namespace) -> None:
    frozen = FrozenViews.read(args.inputs, VIEW_SHA)
    plan = json.loads(args.plan.read_text())
    source_views = json.loads(args.sds_views.read_text())["views"]
    ((near, far),) = {(row["near"], row["far"]) for row in source_views}
    mesh_pin = file_pin(args.proxy.resolve(strict=True))
    if (plan["view_manifest_sha256"], plan["proxy_mesh_sha256"]) != (
        frozen.sha,
        mesh_pin["sha256"],
    ):
        raise ValueError("The MPM plan disagrees with the frozen views or proxy")
    pins = dict(field.split("=", 1) for field in args.track_sha)
    rows = frozen.calibration()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        weather = row["edit"]["weather"]
        grouped[weather["clip_id"]].append(weather)
    if set(pins) != set(grouped) or len(pins) != len(args.track_sha):
        raise ValueError("Supply one completed manifest SHA per frozen QA episode")

    episodes, verified = {}, {}
    for clip_id, weather in grouped.items():
        if len(weather) != 8:
            raise ValueError(f"Expected eight frozen views for {clip_id}")
        ((effect, seed),) = {(item["kind"], item["particle_seed"]) for item in weather}
        directory = (args.tracks / clip_id).resolve(strict=True)
        verified[clip_id] = verify_tracks(
            directory,
            pins[clip_id],
            {
                "schema": "fixed_weather_tracks_v1",
                "complete": True,
                "scheduled_ticks": 500,
                "config_sha256": plan["config_sha256"][effect],
                "mesh_sha256": mesh_pin["sha256"],
                "effect": effect,
                "seed": seed,
            },
            max(item["time_tick"] for item in weather),
        )
        episodes[clip_id] = {
            "effect": effect,
            "particle_seed": seed,
            "tracks": {"path": str(directory), "sha256": pins[clip_id]},
        }

    width, height = IMAGE_SIZE
    empty_rgb = np.zeros((height, width, 3), dtype=np.float32)
    clear = np.ones((height, width), dtype=np.float32)
    output = args.output.absolute()
    if output.exists() or output.is_relative_to(frozen.root):
        raise ValueError("Use a fresh output directory outside the frozen inputs")
    with TemporaryDirectory(prefix=".calibration-", dir=output.parent) as scratch:
        stage = Path(scratch) / "result"
        no_edit = stage / "no-edit"
        no_edit.mkdir(parents=True)
        for row in rows:
            base, _ = frozen.a0(row)
            composed = compose_jpeg(base, IMAGE_SIZE, empty_rgb, clear)
            if composed != base:
                raise ValueError(f"No-edit changed {row['base_sample_id']}")
            (no_edit / f"{row['base_sample_id']}.jpg").write_bytes(composed)
        settings = {
            "schema": "court_fixed_weather_settings_v1",
            "view_manifest_sha256": frozen.sha,
            "proxy_mesh": mesh_pin,
            "near": near,
            "far": far,
            "episodes": episodes,
            # These are calibration probes for the unscaled learned opacity.
            "opacity_strength": {
                effect: {"weak": 1.0, "medium": 1.0} for effect in ("rain", "fog")
            },
        }
        (stage / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        (stage / "inventory.json").write_text(
            json.dumps(
                {"no_edit_identical_jpegs": len(rows), "tracks": verified}, indent=2
            )
            + "\n"
        )
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "plan", "sds-views", "proxy", "tracks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--track-sha", action="append", required=True, metavar="CLIP=SHA"
    )
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
