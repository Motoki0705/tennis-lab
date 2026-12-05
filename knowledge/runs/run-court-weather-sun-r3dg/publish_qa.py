"""Validate the fixed S2 views and publish their linear images as QA JPEGs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
from lighting import encode_linear_jpeg
from prepare_scene import new_output

from src.synthetic_data_generation.dataset.court.scale.publication import (
    contained,
    read_json,
)
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

Json = dict[str, Any]
RUN_DIR = Path(__file__).parent


def publish(request: Path, rendered: Path, output: Path, commit: str) -> Json:
    spec = read_json(request)
    result = read_json(rendered / "renders.json")
    if (
        spec["schema"] != "r3dg_tennis_b00_v1"
        or result["schema"] != "r3dg_linear_render_v1"
        or result["request_sha256"] != file_sha256(request)
        or result["fork_commit"] != commit
        or result["qa"] is not True
        or (rendered / "failed.json").exists()
    ):
        raise ValueError(
            "R3DG render provenance is incomplete or has an unresolved failure"
        )
    expected = [
        (row["camera"]["base_sample_id"], row["light_id"]) for row in spec["render"]
    ]
    actual = [(row["base_sample_id"], row["light_id"]) for row in result["views"]]
    if not expected or actual != expected or len(set(expected)) != len(expected):
        raise ValueError("Rendered views differ from the ordered calibration request")

    published = []
    with new_output(output, request.parent, rendered) as directory:
        for row, entry in zip(spec["render"], result["views"], strict=True):
            camera = row["camera"]
            uid = entry["base_sample_id"]
            if not re.fullmatch(r"[a-f0-9]{64}", uid) or entry["file"] != f"{uid}.npz":
                raise ValueError(f"Invalid rendered sample ID or filename: {uid}")
            source = contained(rendered, entry["file"])
            if file_sha256(source) != entry["sha256"]:
                raise ValueError(f"Linear archive SHA-256 mismatch for {uid}")
            height, width = camera["height"], camera["width"]
            colors = (
                "linear_rgb",
                "sh_linear",
                "learned_pbr_linear",
                "sky_linear",
                "base_color_linear",
            )
            with np.load(source, allow_pickle=False) as planes:
                images: dict[str, Json] = {}
                for name in colors:
                    image = planes[name]
                    if image.dtype != np.float32 or image.shape != (height, width, 3):
                        raise ValueError(f"Invalid {name} raster for {uid}")
                    path = directory / name / f"{uid}.jpg"
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(
                        encode_linear_jpeg(image, row["light"]["display"]["exposure"])
                    )
                    images[name] = {
                        "file": path.relative_to(directory).as_posix(),
                        "sha256": file_sha256(path),
                    }
                alpha = planes["alpha"]
                if (
                    alpha.dtype != np.float32
                    or alpha.shape != (height, width, 1)
                    or not np.isfinite(alpha).all()
                    or alpha.min() < 0
                    or alpha.max() > 1
                ):
                    raise ValueError(f"Invalid alpha raster for {uid}")
            published.append({**entry, "qa_jpegs": images})

        receipt = {
            "schema": "court_weather_sun_r3dg_qa_v1",
            "request_sha256": result["request_sha256"],
            "checkpoint_sha256": result["checkpoint_sha256"],
            "frozen_sha256": result["frozen_sha256"],
            "fork_commit": commit,
            "render_receipt_sha256": file_sha256(rendered / "renders.json"),
            "views": published,
        }
        save_json_atomic(receipt, directory / "qa-manifest.json")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--rendered", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    commit = read_json(RUN_DIR / "vendor.json")["fork"]["commit"]
    publish(args.request, args.rendered, args.output, commit)
    print(file_sha256(args.output / "qa-manifest.json"))


if __name__ == "__main__":
    main()
