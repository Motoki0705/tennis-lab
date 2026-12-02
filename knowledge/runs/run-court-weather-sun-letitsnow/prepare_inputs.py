"""Stage captured B00 training cameras and the adopted ground transform."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from src.synthetic_data_generation.dataset.court.assets import file_sha256

SCENE_SHA = "a81e98d6c2284fea3ef1e8e720a2f521f1f6bf12c2389a3f27de26745bee8816"
VIEW_SHA = "a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b"
COURT_TO_Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)


def read_pin(path: Path, expected: str) -> Path:
    path = path.resolve(strict=True)
    if file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def ground_transform(alignment: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    matches = [
        c
        for c in alignment["layout"]["courts"]
        if c["court_instance_id"] == "court-000"
    ]
    (court,) = matches
    if court["fit_status"] != "accepted" or court["holdout_status"] != "accepted":
        raise ValueError("court-000 must be the accepted fixed ground reference")
    adapter = alignment["metric_scene_adapter"]
    nht_from_metric = np.asarray(adapter["nht_scene_from_metric_scene"]).reshape(4, 4)
    metric_from_court = np.asarray(court["scene_from_court"]).reshape(4, 4)
    nht_from_court = nht_from_metric @ metric_from_court
    scale = float(adapter["nht_scene_units_per_metre"])
    if not np.isfinite(nht_from_court).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid NHT similarity")
    rotation = COURT_TO_Y_UP @ (nht_from_court[:3, :3] / scale).T
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7) or not np.isclose(
        np.linalg.det(rotation), 1
    ):
        raise ValueError("Ground rotation must be proper with the pinned scene scale")
    translation = -rotation @ nht_from_court[:3, 3]
    return rotation, translation, scale


def letterbox_K(
    K: np.ndarray,
    size: tuple[int, int],
    target: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Resize with pixel centers and place the active raster in the target."""
    width, height = size
    out_width, out_height = target
    if min(width, height, out_width, out_height) <= 0:
        raise ValueError("Invalid camera raster dimensions")
    factor = min(out_width / width, out_height / height)
    resized_width, resized_height = round(width * factor), round(height * factor)
    if min(resized_width, resized_height) <= 0:
        raise ValueError("The active raster would be empty")
    left, top = (out_width - resized_width) // 2, (out_height - resized_height) // 2
    sx, sy = resized_width / width, resized_height / height
    A = np.array([[sx, 0, left + (sx - 1) / 2], [0, sy, top + (sy - 1) / 2], [0, 0, 1]])
    return A @ K, (left, top, left + resized_width, top + resized_height)


def captured_train_images(scene: Path, files: dict[str, str]) -> dict[str, int]:
    path = read_pin(scene / "captured-splits.json", files["captured-splits.json"])
    document = json.loads(path.read_text())
    if document["schema"] != "court_weather_sun_captured_splits_v1":
        raise ValueError("Expected the pinned capture split")
    rows = document["images"]
    captures = {r["image"]: r["colmap_image_id"] for r in rows if r["split"] == "train"}
    if not captures or len(captures) != sum(r["split"] == "train" for r in rows):
        raise ValueError("Duplicate or empty capture train membership")
    return captures


def filter_colmap_images(payload: str, captures: dict[str, int]) -> str:
    lines = iter(payload.splitlines())
    selected = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=9)
        observations = next(lines)
        if len(fields) != 10 or observations.startswith("#"):
            raise ValueError("Expected two-line COLMAP image entries")
        image = fields[-1]
        if image in captures:
            if image in selected or int(fields[0]) != captures[image]:
                raise ValueError(f"COLMAP image ID or cardinality changed for {image}")
            selected[image] = f"{line}\n{observations}\n"
    if selected.keys() != captures.keys():
        raise ValueError("COLMAP capture training membership changed")
    return "# Pinned captured train membership\n" + "".join(selected.values())


def stage_scene(
    scene: Path, alignment: Path, bounds_metres: list[float], output: Path
) -> None:
    scene_doc = json.loads(
        read_pin(scene / "scene-manifest.json", SCENE_SHA).read_text()
    )
    if (
        scene_doc["schema"] != "court_weather_sun_scene_v1"
        or scene_doc["scene_id"] != "B00"
    ):
        raise ValueError("Expected the accepted B00 scene export")
    files = scene_doc["files"]
    captures = captured_train_images(scene, files)
    if len(captures) != scene_doc["captured_split_counts"]["train"]:
        raise ValueError("Capture count disagrees with scene manifest")
    alignment_sha = next(
        p["sha256"]
        for p in scene_doc["inputs"]["scene_files"]
        if p["path"] == "alignment/alignment.json"
    )
    R, T, scale = ground_transform(
        json.loads(read_pin(alignment, alignment_sha).read_text())
    )
    x0, z0, x1, z1, top = bounds_metres
    if not np.isfinite(bounds_metres).all() or x0 >= x1 or z0 >= z1 or top <= 0:
        raise ValueError(
            "Expected finite x0 z0 x1 z1 top in the common court-000 y-up frame"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".w2-inputs-") as temporary:
        stage = Path(temporary) / "stage"
        sparse = stage / "sparse/0"
        sparse.mkdir(parents=True)
        (stage / "images").mkdir()
        for image in captures:
            if Path(image).name != image:
                raise ValueError("Expected a regular image basename")
            path = f"images/{image}"
            (stage / path).symlink_to(read_pin(scene / path, files[path]))
        for asset in ("cameras.txt", "points3D.ply"):
            path = f"sparse/0/{asset}"
            (sparse / asset).symlink_to(read_pin(scene / path, files[path]))
        path = "sparse/0/images.txt"
        (sparse / "images.txt").write_text(
            filter_colmap_images(
                read_pin(scene / path, files[path]).read_text(), captures
            )
        )
        record = {
            "schema": "fixed_weather_domain_v1",
            "court": "court-000",
            "alignment_sha256": alignment_sha,
            "ground_R": R.tolist(),
            "ground_T": T.tolist(),
            "nht_scene_units_per_metre": scale,
            "bounds_in_ground": (
                scale * np.array([[x0, 0, z0], [x1, top, z1]])
            ).tolist(),
        }
        (stage / "domain.json").write_text(json.dumps(record, indent=2) + "\n")
        (stage / "source.json").write_text(
            json.dumps(
                {
                    "scene_manifest_sha256": SCENE_SHA,
                    "capture_count": len(captures),
                    "images_sha256": file_sha256(sparse / "images.txt"),
                },
                indent=2,
            )
            + "\n"
        )
        stage.rename(output)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene-export", type=Path, required=True)
    p.add_argument("--alignment", type=Path, required=True)
    p.add_argument(
        "--bounds-metres",
        nargs=5,
        type=float,
        required=True,
        metavar=("X0", "Z0", "X1", "Z1", "TOP"),
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    stage_scene(a.scene_export, a.alignment, a.bounds_metres, a.output)


if __name__ == "__main__":
    main()
