"""Verify the final fog weights and report the assigned fog calibration subset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from frozen_views import FrozenViews
from prepare_inputs import VIEW_SHA
from qa_metrics import evaluate, geometry_summary
from shard_adapter import calibration_samples, file_pin, file_sha256
from weather_strength import STRENGTH_SCHEMA, summarize_strength

from src.utils.io import save_json_atomic


def pin_final_checkpoint(
    checkpoint: Path, expected_sha: str, config: Path, production: Path, output: Path
) -> None:
    import torch

    pin = file_pin(checkpoint)
    if pin["sha256"] != expected_sha:
        raise ValueError("Fog checkpoint SHA differs from the completed LSF receipt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["schema"] != "fixed_weather_sds_v1" or saved["step"] != 1000:
        raise ValueError("Fog calibration requires the final SDS checkpoint")
    config_pin = file_pin(config)
    expected_plan = {
        "effect": "fog",
        "seed": 42,
        "frames": 9,
        "width": 720,
        "height": 480,
        "updates": 1000,
        "clip_start": None,
        "cfg_execution": "batch",
        "config_sha256": config_pin["sha256"],
        "tracks_sha256": file_sha256(production / "mpm-fog" / "manifest.json"),
        "views_sha256": file_sha256(production / "sds-inputs" / "views.json"),
    }
    if any(saved["plan"].get(key) != value for key, value in expected_plan.items()):
        raise ValueError("Fog SDS checkpoint parameters differ from the frozen run")
    save_json_atomic(
        {
            "schema": "court_fixed_weather_checkpoints_v1",
            "effects": {"fog": {"config": config_pin, "checkpoint": pin}},
        },
        output,
    )


def report(args: argparse.Namespace) -> None:
    frozen = FrozenViews.read(args.inputs, VIEW_SHA)
    reference = json.loads((args.preflight / "no-edit-qa.json").read_text())
    if (
        not reference["passed"]
        or reference["view_manifest_sha256"] != frozen.sha
        or reference["anchors_sha256"] != file_sha256(args.anchors)
    ):
        raise ValueError("The frozen no-edit geometry gate has not passed")
    expected = {
        row["base_sample_id"]: row["edit"]["weather"]
        for row in calibration_samples(frozen, "fog")
    }
    if {path.name for path in args.edited.iterdir()} != {
        key + ".jpg" for key in expected
    }:
        raise ValueError("Fog calibration must render exactly its frozen edited IDs")

    sidecar = json.loads(args.edited.with_suffix(".strength.json").read_text())
    if (
        sidecar["schema"] != STRENGTH_SCHEMA
        or sidecar["view_manifest_sha256"] != frozen.sha
        or sidecar["settings_sha256"] != file_sha256(args.preflight / "settings.json")
        or sidecar["checkpoint_sha256"] != file_sha256(args.checkpoints)
        or any(
            row["jpeg_sha256"]
            != file_sha256(args.edited / (row["base_sample_id"] + ".jpg"))
            for row in sidecar["views"]
        )
    ):
        raise ValueError("Fog attenuation reports do not match the edited images")
    groups = summarize_strength(expected, sidecar["views"])

    # The common evaluator receives all 32 rows. The complementary dry
    # controls enter only this report and never the edited image directory.
    with TemporaryDirectory(prefix="fog-geometry-", dir=args.output.parent) as staging:
        control_dir = args.preflight / "no-edit"
        for row in frozen.calibration():
            key = row["base_sample_id"]
            filename = key + ".jpg"
            if key in expected:
                image = args.edited / filename
            else:
                image = control_dir / filename
                if file_sha256(image) != row["a0_jpeg"]["sha256"]:
                    raise ValueError(f"Changed no-edit control for {key}")
            shutil.copyfile(image, Path(staging) / filename)
        qa = evaluate(
            frozen,
            args.anchors,
            Path(staging),
            vendor_format="jpeg",
            max_p95_px=reference["thresholds"]["max_p95_px512"],
            max_missing=None,
            black_level=reference["thresholds"]["black_level_linear"],
            patches=["court-000", "court-001", "line_core"],
        )
    for row in qa["views"]:
        row["treatment"] = (
            "fog" if row["base_sample_id"] in expected else "no-edit-control"
        )
    fog_geometry = geometry_summary(
        [
            point
            for row in qa["views"]
            if row["treatment"] == "fog"
            for point in row["points"]
        ]
    )
    report = {
        "schema": "court_weather_sun_w2_fog_calibration_v1",
        "view_manifest_sha256": frozen.sha,
        "fog_edited_views": len(expected),
        "no_edit_controls": len(qa["views"]) - len(expected),
        "no_edit_gate": {
            "passed": True,
            "sha256": file_sha256(args.preflight / "no-edit-qa.json"),
        },
        "fog_edited_geometry": fog_geometry,
        "complete_finite_inventory": qa["checks"]["complete_finite_inventory"],
        "fog_strength": {key: row for key, row in groups.items() if row["views"]},
        "views": qa["views"],
    }
    save_json_atomic(report, args.output)
    if not report["complete_finite_inventory"]:
        raise ValueError("The calibration report records invalid input images")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pin = modes.add_parser("pin")
    for name in ("checkpoint", "config", "production", "output"):
        pin.add_argument(f"--{name}", type=Path, required=True)
    pin.add_argument("--sha256", required=True)
    qa = modes.add_parser("report")
    for name in ("inputs", "anchors", "preflight", "checkpoints", "edited", "output"):
        qa.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "pin":
        pin_final_checkpoint(
            args.checkpoint, args.sha256, args.config, args.production, args.output
        )
    else:
        report(args)


if __name__ == "__main__":
    main()
