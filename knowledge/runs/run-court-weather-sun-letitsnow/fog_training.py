"""Render and inventory the 512 frozen W2 fog replacements."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from calibration_inputs import verify_tracks
from frozen_views import FrozenViews
from prepare_inputs import VIEW_SHA, read_pin
from shard_adapter import file_sha256, render_samples, resolve_pin
from weather_strength import LEVELS, STRENGTH_SCHEMA, summarize_strength

from src.utils.io import save_json_atomic

SHARD_SIZE = 64
CALIBRATION = "fog-calibration-20261205T001103Z-6e86"
CALIBRATION_SHA = "dd84707faacf5d05f980b47790c06aede8b223b4b7db821e1ad2f84149159e79"
CHECKPOINTS_SHA = "9ca5e57ba95f9691f49c7d7f18b42ed62d8980f0614b23fc5cfbd7767c1b3db2"
SETTINGS_SHA = "2d915cfcbc70a7b2054d450d2ce3b4b3ed19f0922536efbe8b2467bcaaba9505"


def fog_shards(frozen: FrozenViews, level: str) -> list[list[dict[str, Any]]]:
    rows = [
        row
        for row in frozen.rows("train")
        if row["edit"] is not None
        and row["edit"]["weather"]["kind"] == "fog"
        and row["edit"]["weather"]["strength"] == level
    ]
    if len(rows) != 256 or {row["edit"]["weather"]["clip_id"] for row in rows} != {
        f"train-fog-{level}"
    }:
        raise ValueError(f"Unexpected frozen fog inventory for {level}")
    rows.sort(
        key=lambda row: (row["edit"]["weather"]["time_tick"], row["base_sample_id"])
    )
    return [
        rows[start : start + SHARD_SIZE] for start in range(0, len(rows), SHARD_SIZE)
    ]


def verify_shard(
    path: Path, rows: list[dict[str, Any]], settings: Path, checkpoints: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    receipt = json.loads((path / "receipt.json").read_text())
    strength = json.loads(
        read_pin(path / "images.strength.json", receipt["strength_sha256"]).read_text()
    )
    cohort = strength["views"]
    ids = [row["base_sample_id"] for row in rows]
    images = path / "images"
    if (
        strength["schema"] != STRENGTH_SCHEMA
        or strength["view_manifest_sha256"] != VIEW_SHA
        or strength["settings_sha256"] != file_sha256(settings)
        or strength["checkpoint_sha256"] != file_sha256(checkpoints)
        or [row["base_sample_id"] for row in cohort] != ids
        or [row["weather"] for row in cohort]
        != [row["edit"]["weather"] for row in rows]
        or {file.name for file in images.iterdir()} != {f"{key}.jpg" for key in ids}
    ):
        raise ValueError(f"Fog shard does not match its frozen request: {path}")
    for row in cohort:
        read_pin(images / f"{row['base_sample_id']}.jpg", row["jpeg_sha256"])
    return receipt, cohort


def render_level(
    args: argparse.Namespace,
    frozen: FrozenViews,
    settings: dict[str, Any],
    checkpoints: Path,
) -> None:
    level = args.level
    shards = fog_shards(frozen, level)
    assignments = [row["edit"]["weather"] for shard in shards for row in shard]
    ((seed, clip_id),) = {
        (item["particle_seed"], item["clip_id"]) for item in assignments
    }
    tracks = (args.production / "episodes" / clip_id).resolve(strict=True)
    model = json.loads(checkpoints.read_text())["effects"]["fog"]
    points = args.production / "static-3dgs" / "points.sha256"
    track_receipt = verify_tracks(
        tracks,
        args.track_sha,
        {
            "schema": "fixed_weather_tracks_v1",
            "complete": True,
            "scheduled_ticks": 500,
            "config_sha256": model["config"]["sha256"],
            "mesh_sha256": settings["proxy_mesh"]["sha256"],
            "points_sha256": points.read_text().split()[0],
            "effect": "fog",
            "seed": seed,
        },
        max(item["time_tick"] for item in assignments),
    )
    settings["episodes"] = {
        clip_id: {
            "effect": "fog",
            "particle_seed": seed,
            "tracks": {"path": str(tracks), "sha256": args.track_sha},
        }
    }
    out = args.output / level
    out.mkdir(parents=True, exist_ok=True)
    settings_path = out / "settings.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text()) != settings:
            raise ValueError(f"Different settings already recorded at {settings_path}")
    else:
        save_json_atomic(settings, settings_path)
    save_json_atomic(track_receipt, out / "mpm.json")

    args.request = None
    for index, rows in enumerate(shards):
        final = out / f"{index:04d}"
        if not final.exists():
            with TemporaryDirectory(prefix=".fog-shard-", dir=out) as scratch:
                stage = Path(scratch) / "result"
                stage.mkdir()
                args.retain_layers = stage / "layers"
                started = monotonic()
                render_samples(
                    args, frozen, rows, (settings_path, checkpoints), stage / "images"
                )
                layers = json.loads((args.retain_layers / "result.json").read_text())
                shutil.rmtree(args.retain_layers)
                views = list(layers["images"].values())
                receipt = {
                    "wall_seconds": monotonic() - started,
                    "draw_seconds": sum(row["seconds"] for row in views),
                    "peak_active_gaussians": max(row["gaussians"] for row in views),
                    "torch_allocated_bytes": layers["torch_allocated_bytes"],
                    "torch_reserved_bytes": layers["torch_reserved_bytes"],
                    "strength_sha256": file_sha256(stage / "images.strength.json"),
                }
                save_json_atomic(receipt, stage / "receipt.json")
                verify_shard(stage, rows, settings_path, checkpoints)
                stage.rename(final)
        receipt, _ = verify_shard(final, rows, settings_path, checkpoints)
        print(json.dumps({"level": level, "shard": index, **receipt}), flush=True)


def summarize(frozen: FrozenViews, output: Path, checkpoints: Path) -> None:
    expected, measured, shards = {}, [], []
    for level in LEVELS:
        for index, rows in enumerate(fog_shards(frozen, level)):
            root = output / level
            path = root / f"{index:04d}"
            receipt, cohort = verify_shard(
                path, rows, root / "settings.json", checkpoints
            )
            expected.update(
                {row["base_sample_id"]: row["edit"]["weather"] for row in rows}
            )
            measured.extend(cohort)
            shards.append(
                {
                    "path": str(path.relative_to(output)),
                    "settings_sha256": file_sha256(root / "settings.json"),
                    "receipt_sha256": file_sha256(path / "receipt.json"),
                    "jpeg_bytes": sum(
                        file.stat().st_size for file in (path / "images").iterdir()
                    ),
                    **receipt,
                }
            )
    groups = summarize_strength(expected, measured)
    report = {
        "schema": "court_weather_sun_w2_train_fog_v1",
        "view_manifest_sha256": frozen.sha,
        "checkpoint_bundle_sha256": CHECKPOINTS_SHA,
        "n_views": len(measured),
        "groups": {f"fog-{level}": groups[f"fog-{level}"] for level in LEVELS},
        "shards": shards,
    }
    save_json_atomic(report, output / "fog-strength.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "inputs",
        "production",
        "output",
        "vendor-python",
        "vendor-source",
        "strength-scene-root",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--level", choices=LEVELS, required=True)
    parser.add_argument("--track-sha")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    frozen = FrozenViews.read(args.inputs, VIEW_SHA)
    if args.output.resolve().is_relative_to(frozen.root):
        raise ValueError("Write fog results outside the frozen input root")
    calibration = args.production / CALIBRATION
    qa = json.loads(read_pin(calibration / "fog-qa.json", CALIBRATION_SHA).read_text())
    if (
        qa["view_manifest_sha256"] != frozen.sha
        or qa["no_edit_gate"]["passed"] is not True
        or qa["complete_finite_inventory"] is not True
    ):
        raise ValueError("The final fog calibration gate has not passed")
    checkpoints = read_pin(calibration / "checkpoints.json", CHECKPOINTS_SHA)
    fog = json.loads(checkpoints.read_text())["effects"]["fog"]
    for key in ("checkpoint", "config"):
        resolve_pin(checkpoints.parent, fog[key])
    settings_path = args.production / "calibration-preflight" / "settings.json"
    settings = json.loads(read_pin(settings_path, SETTINGS_SHA).read_text())
    resolve_pin(settings_path.parent, settings["proxy_mesh"])
    if args.preflight:
        for level in LEVELS:
            shards = fog_shards(frozen, level)
            for row in (shards[0][0], shards[-1][-1]):
                frozen.a0(row)
            print(
                json.dumps(
                    {"level": level, "shard_sizes": [len(shard) for shard in shards]}
                )
            )
        return
    if args.track_sha is None:
        parser.error("--track-sha is required for rendering")
    render_level(args, frozen, settings, checkpoints)
    if args.level == "medium":
        summarize(frozen, args.output, checkpoints)


if __name__ == "__main__":
    main()
