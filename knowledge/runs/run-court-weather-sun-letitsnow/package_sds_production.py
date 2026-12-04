"""Check the finished B00 MPM tracks and package the SDS inputs."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from package_sds_captures import sha256
from verify_sds_inputs import EMBEDDING_SHA

EFFECTS = ("rain", "fog")
TICK_COUNT = 500
CAPTURE_RECEIPT_SHA = "2c91faaf5ae9cf094344775a031f082205af66f70bb9b9ac80d18eeff76ff021"


def check_sha(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"Changed input {path}")


def track_inventory(
    path: Path, effect: str, plan: dict[str, Any], points_sha: str
) -> dict[str, str]:
    manifest = path / "manifest.json"
    tracks = json.loads(manifest.read_text())
    expected = {
        "schema": "fixed_weather_tracks_v1",
        "effect": effect,
        "scheduled_ticks": TICK_COUNT,
        "seed": 42,
        "config_sha256": plan["config_sha256"][effect],
        "mesh_sha256": plan["proxy_mesh_sha256"],
        "ground_sha256": plan["domain_sha256"],
        "points_sha256": points_sha,
    }
    if (
        tracks.get("complete") is not True
        or any(tracks.get(key) != value for key, value in expected.items())
        or len(tracks["ticks"]) != TICK_COUNT
    ):
        raise ValueError(f"{effect} tracks do not match the frozen production plan")
    files = {"manifest.json": sha256(manifest)}
    for tick, entry in enumerate(tracks["ticks"]):
        name = f"{tick:06d}.npy"
        array = path / name
        if array.stat().st_size != entry["bytes"]:
            raise ValueError(f"Unexpected track byte count for {array}")
        check_sha(array, entry["sha256"])
        files[name] = entry["sha256"]
    return files


def bundle(
    production: Path, configs: Path, embeddings: Path, plan_sha: str, out: Path
) -> dict[str, Any]:
    plan_path = production / "plan.json"
    check_sha(plan_path, plan_sha)
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != "w2_b00_production_plan_v1":
        raise ValueError("Expected the frozen production plan")

    capture = production / "sds-inputs"
    receipt = capture / "receipt.json"
    check_sha(receipt, CAPTURE_RECEIPT_SHA)
    capture_record = json.loads(receipt.read_text())
    views = capture / "views.json"
    check_sha(views, capture_record["views_sha256"])
    camera = json.loads(views.read_text())
    if (
        capture_record["schema"] != "w2_b00_nht_capture_cache_v1"
        or camera["schema"] != "fixed_weather_views_v1"
        or camera["mesh_sha256"] != plan["proxy_mesh_sha256"]
        or camera["scene_manifest_sha256"] != plan["scene_manifest_sha256"]
        or capture_record["capture_view_count"] != 429
        or plan["static_camera_count"] != 429
        or len(camera["views"]) != 429
    ):
        raise ValueError("The capture cache does not match the production plan")

    fit = production / "static-3dgs"
    points_sha, points_name = (fit / "points.sha256").read_text().split()
    if points_name != "point_cloud/iteration_30000/point_cloud.ply":
        raise ValueError("Expected the final static point cloud")
    points = fit / points_name
    check_sha(points, points_sha)
    domain = production / "domain.json"
    check_sha(domain, plan["domain_sha256"])
    launcher_dir = Path(__file__).resolve().parent
    staged = {
        "plan.json": plan_path,
        "domain.json": domain,
        "static.ply": points,
        "meiji_sds_smoke.sh": launcher_dir / "meiji_sds_smoke.sh",
        "vendor.json": launcher_dir / "vendor.json",
    }
    pins = {
        "plan.json": plan_sha,
        "domain.json": plan["domain_sha256"],
        "static.ply": points_sha,
        "meiji_sds_smoke.sh": sha256(staged["meiji_sds_smoke.sh"]),
        "vendor.json": sha256(staged["vendor.json"]),
        "sds-inputs/receipt.json": CAPTURE_RECEIPT_SHA,
        "sds-inputs/views.json": capture_record["views_sha256"],
    }
    for effect in EFFECTS:
        config = f"{effect}.json"
        check_sha(configs / config, plan["config_sha256"][effect])
        staged[config] = configs / config
        pins[config] = plan["config_sha256"][effect]
        t5 = f"{effect}-t5.pth"
        check_sha(embeddings / t5, EMBEDDING_SHA[effect])
        pins[t5] = EMBEDDING_SHA[effect]
        tracks = production / f"mpm-{effect}"
        for name, digest in track_inventory(tracks, effect, plan, points_sha).items():
            key = f"mpm-{effect}/{name}"
            staged[key] = tracks / name
            pins[key] = digest

    with TemporaryDirectory(dir=out, prefix=".sds-production-") as temporary:
        stage = Path(temporary) / "input"
        stage.mkdir()
        for name, path in staged.items():
            target = stage / name
            target.parent.mkdir(exist_ok=True)
            target.symlink_to(path.resolve(strict=True))
        manifest = stage / "transfer.sha256"
        manifest.write_text(
            "".join(f"{value}  {name}\n" for name, value in sorted(pins.items()))
        )
        manifest_sha = sha256(manifest)
        name = f"w2-sds-production-{manifest_sha[:12]}"
        target = out / name
        sidecar = out / f"{name}.files.json"
        archive_name = "production.tar.zst"
        if target.exists():
            archive = target / archive_name
            expected = json.loads(sidecar.read_text())["files"][archive_name]
            check_sha(archive, expected)
        else:
            archive_dir = Path(temporary) / name
            archive_dir.mkdir()
            archive = archive_dir / archive_name
            subprocess.run(
                [
                    "tar",
                    "-C",
                    str(stage),
                    "--dereference",
                    "--mtime=@0",
                    "--owner=0",
                    "--group=0",
                    "--numeric-owner",
                    "--use-compress-program=zstd -T1 -3",
                    "-cf",
                    str(archive),
                    "--files-from=-",
                ],
                input="\n".join(sorted((*staged, "transfer.sha256"))) + "\n",
                text=True,
                check=True,
            )
            with sidecar.open("x") as stream:
                json.dump(
                    {"schema_version": 1, "files": {archive_name: sha256(archive)}},
                    stream,
                    indent=2,
                )
                stream.write("\n")
            archive_dir.rename(target)
            archive = target / archive_name
        return {
            "name": name,
            "manifest_sha256": manifest_sha,
            "sidecar_sha256": sha256(sidecar),
            "archive_sha256": json.loads(sidecar.read_text())["files"][archive_name],
            "archive_bytes": archive.stat().st_size,
            "file_pins": len(pins),
            "static_points_sha256": points_sha,
            "track_manifest_sha256": {
                effect: pins[f"mpm-{effect}/manifest.json"] for effect in EFFECTS
            },
            "capture_receipt_sha256": CAPTURE_RECEIPT_SHA,
            "capture_views_sha256": pins["sds-inputs/views.json"],
            "launcher_sha256": pins["meiji_sds_smoke.sh"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    parser.add_argument("configs", type=Path)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("plan_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = bundle(
        args.production, args.configs, args.embeddings, args.plan_sha256, args.output
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
