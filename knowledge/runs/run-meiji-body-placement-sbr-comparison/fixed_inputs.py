"""Verify the fixed release, split, and person component lineage before replay."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from src.tennis_scene.evaluation.body_placement.replay import geometry_asset_paths
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256

PROTOCOL = Path(__file__).with_name("protocol.json")
PERSON_COMPONENTS = (
    "multiview_scene_inputs",
    "body_view_selection",
    "hmr2_features",
    "gvhmr",
    "body_placement",
    "scene_assembly",
)


def read_json(path: Path, expected_sha: str | None = None) -> Any:
    if expected_sha is not None and dual_sha256(path) != expected_sha:
        raise ValueError(f"SHA-256 mismatch in {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def bound_scene(root: Path, record: dict[str, Any]) -> StoreReader:
    scene = record["scene"]
    path = root / scene["path"]
    store = StoreReader(path, document=read_json(path, scene["sha256"]))
    if store.source_sha256 != scene["source_sha256"]:
        raise ValueError(f"Unexpected source at {path}")
    return store


def replace_array_references(value: Any, arrays: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        if set(value) == {"array"}:
            return arrays[value["array"]]
        return {
            key: replace_array_references(item, arrays) for key, item in value.items()
        }
    if isinstance(value, list):
        return [replace_array_references(item, arrays) for item in value]
    return value


def person_signature(node: str, document: dict[str, Any]) -> Any:
    payload = document["payload"]
    if node == "multiview_scene_inputs":
        payload = {key: payload[key] for key in ("people", "alignment", "calibration")}
    elif node == "scene_assembly":
        payload = {
            key: item
            for key, item in payload.items()
            if key.startswith(("player_", "human_", "smpl_"))
        }
    return (
        "implementation" in document["identity"],
        document["identity"].get("implementation"),
        replace_array_references(payload, document["arrays"]),
    )


def pin(
    benchmark: Path,
    reference: Path,
    models: Path,
    output: Path,
    verified_log: Path | None = None,
) -> None:
    code_commit = head()
    plan = read_json(PROTOCOL)
    released = read_json(benchmark / "manifest.json", plan["manifest_sha256"])
    historical = read_json(reference / "manifest.json", plan["v1_manifest_sha256"])
    if (
        released["benchmark_id"] != plan["benchmark_id"]
        or historical["benchmark_id"] != "meiji_4cam/multiview-v1"
        or historical["provenance"]["code_commit"] != plan["v1_code_commit"]
        or released["splits"]["seed"] != plan["seed"]
        or len(released["clips"]) != 69
    ):
        raise ValueError(
            "Unexpected benchmark, v1 provenance, split seed, or clip count"
        )
    for selected, split in (("validation", "val"), ("test", "test")):
        cohort = {f"video_000/{clip}" for clip in plan[selected]}
        if len(cohort) != 4 or cohort - set(released["splits"][split]["clip_ids"]):
            raise ValueError(f"Invalid subset of the fixed {split} split")
    if set(plan["diagnostic"]) & (set(plan["validation"]) | set(plan["test"])):
        raise ValueError("Fixed evaluation and diagnostic subsets overlap")

    inventory = benchmark / "SHA256SUMS"
    if dual_sha256(inventory) != plan["sha256sums_sha256"]:
        raise ValueError("Release checksum inventory changed")
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "input-receipt.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    if verified_log is None:
        verified_log = output / "release-sha256.log"
        with verified_log.open("x", encoding="utf-8") as log:
            subprocess.run(
                ["sha256sum", "--strict", "-c", "SHA256SUMS"],
                cwd=benchmark,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    listed_files = [
        line.split("  ", 1)[1]
        for line in inventory.read_text(encoding="utf-8").splitlines()
    ]
    check_log = verified_log.read_text(encoding="utf-8").splitlines()
    if check_log != [f"{name}: OK" for name in listed_files]:
        raise ValueError(
            "The release checksum log must cover every pinned file successfully"
        )

    assets = {
        key: dual_sha256(path) for key, path in geometry_asset_paths(models).items()
    }
    clips = {}
    relinked = []
    absent_implementation = set()
    for new, old in zip(released["clips"], historical["clips"], strict=True):
        ident = new["clip_id"]
        if any(
            new[name] != old[name]
            for name in ("clip_id", "cameras", "players", "clip_json")
        ):
            raise ValueError(f"Person and camera manifest entries differ in {ident}")
        current, past = bound_scene(benchmark, new), bound_scene(reference, old)
        if current.source != past.source:
            raise ValueError(f"The scene source changed in {ident}")
        changed = []
        nodes = {}
        for node in PERSON_COMPONENTS:
            before, after = past.descriptor(node), current.descriptor(node)
            if person_signature(node, before) != person_signature(node, after):
                raise ValueError(
                    f"Person payload or array checksum changed in {ident} {node}"
                )
            if "implementation" not in after["identity"]:
                absent_implementation.add(node)
            if (
                node in PERSON_COMPONENTS[1:-1]
                and before["identity"]["settings"] != after["identity"]["settings"]
            ):
                raise ValueError(f"Person model settings changed in {ident} {node}")
            if past.references[node] != current.references[node]:
                changed.append(node)
            nodes[node] = current.references[node]["sha256"]
            if node == "body_placement":
                expected = after["identity"]["settings"]["models"]["body"]["assets"]
                if assets != {key: value["sha256"] for key, value in expected.items()}:
                    raise ValueError(f"Body model checksums changed in {ident}")
        if changed:
            relinked.append(ident)
        metadata = read_json(
            benchmark / new["clip_json"]["path"], new["clip_json"]["sha256"]
        )
        clips[Path(ident).name] = {
            "frames": new["frames"],
            "fps": new["fps"],
            "scene": new["scene"],
            "cameras": new["cameras"],
            "person_component_sha256": nodes,
            "source_time_range_s": [
                metadata["global_start_sec"],
                metadata["global_end_sec"],
            ],
        }
    if len(clips) != 69:
        raise ValueError("Every fixed clip must have a unique name")
    source_gap = min(clips[c]["source_time_range_s"][0] for c in plan["test"]) - max(
        clips[c]["source_time_range_s"][1] for c in plan["validation"]
    )
    if source_gap <= 100.0:
        raise ValueError("The fixed validation/test source-time buffer was violated")
    write_json(
        receipt,
        {
            "benchmark_id": plan["benchmark_id"],
            "benchmark_manifest_sha256": plan["manifest_sha256"],
            "sha256sums_sha256": plan["sha256sums_sha256"],
            "verified_release_files": len(listed_files),
            "verified_release_log_sha256": dual_sha256(verified_log),
            "v1_manifest_sha256": plan["v1_manifest_sha256"],
            "v1_code_commit": plan["v1_code_commit"],
            "person_components_equal_clips": len(clips),
            "person_components_relinked_clips": relinked,
            "components_without_implementation_id": sorted(absent_implementation),
            "body_assets_sha256": assets,
            "validation_to_test_gap_s": source_gap,
            "protocol_sha256": dual_sha256(PROTOCOL),
            "code_commit": code_commit,
            "clips": clips,
        },
    )
    print(f"Pinned {len(clips)} clips and wrote {receipt}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("benchmark", "v1", "body-models", "output"):
        cli.add_argument(f"--{option}", type=Path, required=True)
    cli.add_argument("--verified-release-log", type=Path)
    args = cli.parse_args()
    pin(
        args.benchmark,
        args.v1,
        args.body_models,
        args.output,
        args.verified_release_log,
    )
