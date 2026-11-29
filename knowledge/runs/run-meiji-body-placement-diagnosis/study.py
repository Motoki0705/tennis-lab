"""Replay and audit the pinned four-camera placement cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

import numpy as np
import scipy
import torch
from src.tennis_scene.evaluation.body_placement.metrics import (
    coverage,
    distribution,
    excluded_reprojection,
    first_missing,
    input_support,
    missing_counts,
    solver_effort,
)
from src.tennis_scene.evaluation.body_placement.replay import (
    cpu_geometry,
    geometry_asset_paths,
    open_placement_clip,
    placement_parity,
    replay_placement,
)
from src.tennis_scene.evaluation.body_placement.stages import (
    StageRecorder,
    angular_motion,
    motion_summary,
    renderer_rotation,
    rotation_distance,
)

from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256

BENCHMARK_SHA = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
REFERENCE_SHA = "b9a33f87ac980c55ebc285c9a5a6f5edd657687be920aea2e14857c1ee845a45"
SOURCE_CODE = "01421ac96bbf9472258a930d42c8688c1d546ae0"
REPLAY_BASE = "2f06668923c493c0b3899dcaa8305916bed3e42a"
COMPONENTS = (
    "multiview_scene_inputs",
    "body_view_selection",
    "hmr2_features",
    "gvhmr",
    "body_placement",
    "scene_assembly",
)
EXPECTED = {
    "no_id_observation": 2502,
    "solver_failed": 1006,
    "no_body_camera_unobserved": 115,
    "no_body_sampling_or_selection": 125,
    "insufficient_joints": 22,
    "mesh_reprojection": 509,
    "times_any_missing": 4279,
    "four_mesh_valid_times": 41949,
    "times": 46228,
}


def read_json(path: Path, sha256: str | None = None) -> dict[str, Any]:
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Checksum mismatch: {path}")
    return json.loads(data)


def dump(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as sink:
        json.dump(value, sink, allow_nan=False, ensure_ascii=False, indent=2)
        sink.write("\n")


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def sha_inventory(path: Path) -> dict[str, str]:
    lines = [line.split("  ", 1) for line in path.read_text().splitlines()]
    inventory = {name: digest for digest, name in lines}
    if len(inventory) != len(lines):
        raise ValueError(f"Duplicate files in {path}")
    return inventory


def array_identities(value: Any, arrays: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        if set(value) == {"array"}:
            return arrays[value["array"]]
        return {key: array_identities(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [array_identities(item, arrays) for item in value]
    return value


def people_payload(node: str, document: dict[str, Any]) -> Any:
    payload = document["payload"]
    if node == "multiview_scene_inputs":
        payload = {key: payload[key] for key in ("people", "alignment", "calibration")}
    elif node == "scene_assembly":
        payload = {
            key: value
            for key, value in payload.items()
            if key.startswith(("player_", "smpl_", "human_"))
        }
    return array_identities(payload, document["arrays"])


def pin(args: argparse.Namespace) -> None:
    root, previous = args.benchmark.resolve(), args.v1.resolve()
    released = read_json(root / "manifest.json", BENCHMARK_SHA)
    historical = read_json(previous / "manifest.json", REFERENCE_SHA)
    if (
        released["benchmark_id"] != "meiji_4cam/multiview-v5"
        or historical["benchmark_id"] != "meiji_4cam/multiview-v1"
        or historical["provenance"]["code_commit"] != SOURCE_CODE
        or len(released["clips"]) != 69
    ):
        raise ValueError(
            "Unexpected benchmark release or original placement provenance"
        )
    plan = read_json(args.split)
    if (
        plan["benchmark_id"] != released["benchmark_id"]
        or plan["benchmark_manifest_sha256"] != BENCHMARK_SHA
    ):
        raise ValueError("Cohort plan does not pin the benchmark")
    for selected, split in (("validation", "val"), ("test", "test")):
        if len(set(plan[selected])) != 4 or set(plan[selected]) - set(
            released["splits"][split]["clip_ids"]
        ):
            raise ValueError(f"Invalid fixed {split} subset")
    if set(plan["diagnostic"]) & (set(plan["validation"]) | set(plan["test"])):
        raise ValueError("Diagnosis overlaps the evaluation cohort")

    inventory_path = root / "SHA256SUMS"
    inventory = sha_inventory(inventory_path)
    verified = args.verified_log.read_text().splitlines()
    if len(verified) != len(inventory) or set(verified) != {
        f"{name}: OK" for name in inventory
    }:
        raise ValueError(
            "Expected a complete successful sha256sum -c SHA256SUMS receipt"
        )
    recordings = sha_inventory(args.raw_sums)
    if recordings.keys() != {f"cam{view}.mp4" for view in range(4)}:
        raise ValueError("Missing original recording checksum")
    if inventory["manifest.json"] != BENCHMARK_SHA:
        raise ValueError("Manifest and checksum inventory disagree")

    clips: dict[str, Any] = {}
    relinked: list[str] = []
    body_assets = None
    for v5, v1 in zip(released["clips"], historical["clips"], strict=True):
        ident = v5["clip_id"]
        for name in ("clip_id", "cameras", "clip_json", "players"):
            if v5[name] != v1[name]:
                raise ValueError(f"Manifest metadata differs at {ident}: {name}")
        for record in [
            v5["clip_json"],
            v5["scene"],
            *v5["cameras"],
            *v5["exports"].values(),
        ]:
            if inventory[record["path"]] != record["sha256"]:
                raise ValueError(
                    f"Released inventory and manifest disagree at {ident}: {record['path']}"
                )
        prior = StoreReader(
            previous / v1["scene"]["path"],
            document=read_json(previous / v1["scene"]["path"], v1["scene"]["sha256"]),
        )
        current = StoreReader(
            root / v5["scene"]["path"],
            document=read_json(root / v5["scene"]["path"], v5["scene"]["sha256"]),
        )
        if (
            current.source != prior.source
            or current.source_sha256 != v5["scene"]["source_sha256"]
        ):
            raise ValueError(f"Scene source provenance differs at {ident}")
        clip_metadata = read_json(
            root / v5["clip_json"]["path"], v5["clip_json"]["sha256"]
        )
        for camera_meta, manifest_camera in zip(
            clip_metadata["cameras"], v5["cameras"], strict=True
        ):
            video_id = Path(camera_meta["source_path"]).name
            camera_id = manifest_camera["camera_id"]
            if (
                camera_meta["camera_id"] != camera_id
                or video_id != f"{camera_id}.mp4"
                or Path(manifest_camera["path"]).name != video_id
            ):
                raise ValueError(f"Original source camera order differs: {ident}")
        if [
            (v["camera_id"], v["sha256"], v["num_frames"], v["fps"])
            for v in current.source["videos"]
        ] != [
            (v["camera_id"], v["sha256"], v["num_frames"], v["fps"])
            for v in v5["cameras"]
        ]:
            raise ValueError(
                f"Scene source media disagree with the benchmark manifest: {ident}"
            )
        changed = []
        code_fingerprints = {}
        for node in COMPONENTS:
            old, new = prior.descriptor(node), current.descriptor(node)
            if old["identity"].get("implementation") != new["identity"].get(
                "implementation"
            ):
                raise ValueError(f"Person code provenance changed at {ident}: {node}")
            code_fingerprints[node] = new["identity"].get("implementation")
            if people_payload(node, old) != people_payload(node, new):
                raise ValueError(
                    f"v1/v5 person payload or array checksum differs at {ident}: {node}"
                )
            if prior.references[node] != current.references[node]:
                changed.append(node)
        if changed:
            relinked.append(ident)
        assets = current.descriptor("body_placement")["identity"]["settings"]["models"][
            "body"
        ]["assets"]
        if body_assets is None:
            body_assets = assets
        elif assets != body_assets:
            raise ValueError(f"Saved placement used different body assets at {ident}")
        clips[ident] = {
            "frames": v5["frames"],
            "fps": v5["fps"],
            "source_time_range_s": [
                clip_metadata["global_start_sec"],
                clip_metadata["global_end_sec"],
            ],
            "clip_json": v5["clip_json"],
            "cameras": v5["cameras"],
            "scene": v5["scene"],
            "exports": v5["exports"],
            "components": current.references,
            "person_component_code_fingerprints": code_fingerprints,
            "person_components_relinked_vs_v1": changed,
        }
    for val_id in plan["validation"]:
        for test_id in plan["test"]:
            separation = (
                clips[test_id]["source_time_range_s"][0]
                - clips[val_id]["source_time_range_s"][1]
            )
            if separation <= 100:
                raise ValueError("Fixed val/test source-time buffer was violated")
    paths = geometry_asset_paths(args.body_models)
    if body_assets is None or paths.keys() != body_assets.keys():
        raise ValueError("Missing standard body asset inventory")
    verified_assets = {}
    for name, path in paths.items():
        measured = dual_sha256(path)
        if measured != body_assets[name]["sha256"]:
            raise ValueError(f"Current geometry checksum disagrees: {name}")
        verified_assets[name] = {
            "relative_path": str(path.relative_to(args.body_models.resolve())),
            "sha256": measured,
        }

    dump(
        args.output,
        {
            "schema_version": 1,
            "benchmark_id": released["benchmark_id"],
            "benchmark_manifest_sha256": BENCHMARK_SHA,
            "sha256sums_sha256": dual_sha256(inventory_path),
            "verified_benchmark_files": len(verified),
            "original_recording_sha256": recordings,
            "v1_manifest_sha256": REFERENCE_SHA,
            "v1_code_commit": SOURCE_CODE,
            "replay_base_commit": REPLAY_BASE,
            "pin_code_commit": git_head(),
            "split_sha256": dual_sha256(args.split),
            "split": plan,
            "body_assets": verified_assets,
            "v1_v5_equal_person_component_clips": len(clips),
            "v1_v5_relinked_component_clips": relinked,
            "clips": clips,
        },
    )
    print(
        "Verified",
        len(clips),
        "clips;",
        len(verified),
        "release files;",
        len(relinked),
        "relinked person lineages",
        flush=True,
    )


def export_stages(
    root: Path, record: dict[str, Any], saved: Any, arrays: dict[str, Any]
) -> dict[str, Any]:
    path = root / record["exports"]["scene/scene"]["path"]
    with np.load(path, allow_pickle=False) as npz:
        exported_mask = npz["player_smpl_valid"]
        exported_rotation = renderer_rotation(
            npz["player_yaw"], npz["smpl_global_orient"], exported_mask
        )
        export_pos = npz["player_position"]
    saved_rotation = renderer_rotation(saved.yaw, saved.global_orient, saved.smpl_valid)
    delta = rotation_distance(exported_rotation, saved_rotation)
    finite = np.isfinite(delta)
    arrays.update(
        {
            "saved_root_valid": saved.root_valid,
            "saved_heading_valid": saved.heading_valid,
            "saved_mesh_valid": saved.smpl_valid,
            "saved_root_reason": saved.root_reasons,
            "saved_root_position_court_m": np.where(
                saved.root_valid[..., None], saved.position, np.nan
            ),
            "export_mesh_valid": exported_mask,
            "exported_root_body_to_court": exported_rotation,
            "export_contract_delta_rad": delta,
            "export_step_rad": angular_motion(
                exported_rotation,
                exported_mask,
                arrays["body_segment_id"],
                record["fps"],
            ).step_rad,
        }
    )
    return {
        "mesh_mask_differences": int((exported_mask != saved.smpl_valid).sum()),
        "orientation_delta_rad": distribution(delta[finite]),
        "position_exact": bool(np.array_equal(export_pos, saved.position)),
    }


def scan(args: argparse.Namespace) -> None:
    root = args.benchmark.resolve()
    pinned = read_json(args.manifest, args.manifest_sha256)
    if dual_sha256(root / "manifest.json") != pinned["benchmark_manifest_sha256"]:
        raise ValueError("Benchmark does not match the fixed manifest")
    candidates = tuple(args.clip or pinned["clips"].keys())
    first = tuple(args.first or ())
    if set(first) - set(candidates) or len(set(first)) != len(first):
        raise ValueError("Replay priority must contain unique selected clip IDs")
    chosen = (*first, *(ident for ident in candidates if ident not in first))
    if len(set(chosen)) != len(chosen):
        raise ValueError("Duplicate clips in replay")
    args.output.mkdir(parents=True, exist_ok=False)
    overrides = read_json(args.overrides) if args.overrides else {}
    paths = geometry_asset_paths(args.body_models)
    reused = set()
    if args.reuse_scan:
        previous = read_json(args.reuse_scan / "summary.json")
        if (
            args.saved_only
            or previous["code_commit"] != git_head()
            or previous["pin_manifest_sha256"] != args.manifest_sha256
            or previous["overrides"] != overrides
        ):
            raise ValueError(
                "Prior replay does not match the current code, inputs and solver settings"
            )
        reused = set(previous["clips"])
    reports = []
    for ident in chosen:
        record = pinned["clips"][ident]
        clip_out = args.output / Path(ident).name
        if ident in reused:
            source = args.reuse_scan / clip_out.name
            with np.load(source / "stages.npz", allow_pickle=False) as archive:
                if str(archive["scene_index_sha256"]) != record["scene"]["sha256"]:
                    raise ValueError(
                        f"Prior trace has the wrong scene identity: {ident}"
                    )
            shutil.copytree(source, clip_out)
            reports.append(read_json(clip_out / "metrics.json"))
            print(ident, "reused verified pilot archive", flush=True)
            continue
        clip_out.mkdir()
        wall_start, cpu_start = perf_counter(), process_time()
        clip = open_placement_clip(
            root / record["scene"]["path"], scene_sha256=record["scene"]["sha256"]
        )
        saved = clip.read_saved_placement()
        config = clip.config(overrides)
        support = input_support(clip, config)
        missing = first_missing(saved, support)
        saved_coverage = coverage(saved, support)
        saved_stats = missing_counts(missing)
        if args.saved_only:
            report = {
                "clip_id": ident,
                "saved_coverage": saved_coverage,
                "saved_missing": saved_stats,
            }
        else:
            # Stored masks/codes and every file checksum are checked separately.
            # Run timer starts before the deterministic CPU mesh model is loaded.
            stage = StageRecorder(clip, support, config)
            with cpu_geometry(clip, paths) as geometry:
                fit_wall, fit_cpu = perf_counter(), process_time()
                players = replay_placement(
                    clip, geometry, config=config, trace_sink=stage
                )
                wall_cost, cpu_cost = (
                    perf_counter() - fit_wall,
                    process_time() - fit_cpu,
                )
            arrays = stage.finish(players)
            arrays["schema_version"] = np.asarray(1)
            arrays["fps"] = np.asarray(clip.source.fps)
            arrays["clip_id"] = np.asarray(ident)
            arrays["scene_index_sha256"] = np.asarray(record["scene"]["sha256"])
            arrays["benchmark_manifest_sha256"] = np.asarray(
                pinned["benchmark_manifest_sha256"]
            )
            arrays["replay_code_commit"] = np.asarray(git_head())
            exported = export_stages(root, record, saved, arrays)
            np.savez_compressed(clip_out / "stages.npz", **arrays)
            report = {
                "clip_id": ident,
                "config": asdict(clip.resolved_config(config)),
                "saved_coverage": saved_coverage,
                "saved_missing": saved_stats,
                "replay_coverage": coverage(players, support, baseline=saved),
                "replay_missing": missing_counts(first_missing(players, support)),
                "S0_parity": placement_parity(saved, players),
                "export_parity": exported,
                "solver_effort": solver_effort(players),
                "saved_solver_effort": solver_effort(saved),
                "intervals": {
                    key: row["intervals"]
                    for key, row in players.diagnostics["players"].items()
                },
                "motion": motion_summary(arrays),
                "court_rotation_geometry_rows": int(
                    arrays["geometry_heading_valid"].sum()
                ),
                "renderer_contract_delta_rad": distribution(
                    arrays["renderer_contract_delta_rad"][
                        np.isfinite(arrays["renderer_contract_delta_rad"])
                    ]
                ),
                "excluded_camera_reprojection": excluded_reprojection(
                    arrays["fitted_joints_court_m"],
                    players.smpl_valid,
                    clip.people.grouped,
                    clip.cameras,
                    clip.people.skeleton.inliers,
                    support,
                ),
                "replay_wall_s": wall_cost,
                "replay_cpu_s": cpu_cost,
            }
        report.update(
            {
                "frames": record["frames"],
                "total_wall_s": perf_counter() - wall_start,
                "total_cpu_s": process_time() - cpu_start,
                "process_peak_rss_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
            }
        )
        dump(clip_out / "metrics.json", report)
        reports.append(report)
        print(
            ident,
            "saved four-mesh-valid",
            saved_coverage["validity"]["mesh"]["all_players_valid_times"],
            "wall",
            round(report["total_wall_s"], 2),
            "s",
            "parity",
            report.get("S0_parity"),
            flush=True,
        )
        # Release old clips before opening the next large mmap and geometry.
        del saved, clip
        if not args.saved_only:
            del players, stage, arrays

    reasons = reports[0]["saved_missing"]["reason_priority"]
    totals = {
        name: {
            measure: sum(
                r["saved_missing"]["by_reason"][name][measure] for r in reports
            )
            for measure in ("player_frames", "times_any_player", "times_exclusive")
        }
        for name in reasons
    }
    saved_times = sum(r["frames"] for r in reports)
    missing_times = sum(r["saved_missing"]["times_any_missing"] for r in reports)
    mesh_times = sum(
        r["saved_coverage"]["validity"]["mesh"]["all_players_valid_times"]
        for r in reports
    )
    observed = {
        **{name: row["times_exclusive"] for name, row in totals.items()},
        "times": saved_times,
        "times_any_missing": missing_times,
        "four_mesh_valid_times": mesh_times,
    }
    combined = {
        "benchmark_manifest_sha256": pinned["benchmark_manifest_sha256"],
        "pin_manifest_sha256": args.manifest_sha256,
        "code_commit": git_head(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "clips": list(chosen),
        "overrides": overrides,
        "reason_priority": reasons,
        "saved_missing_by_reason": totals,
        "saved_four_mesh_valid_times": mesh_times,
        "times": saved_times,
        "saved_times_any_missing": missing_times,
        "saved_times_multiple_reasons": sum(
            r["saved_missing"]["times_multiple_reasons"] for r in reports
        ),
        "saved_user_diagnostic_deltas": {
            name: observed[name] - value for name, value in EXPECTED.items()
        }
        if len(chosen) == 69
        else None,
        "clip_total_wall_s": distribution(
            np.array([r["total_wall_s"] for r in reports])
        ),
        "total_cpu_s": sum(r["total_cpu_s"] for r in reports),
        "peak_process_rss_kib": max(r["process_peak_rss_kib"] for r in reports),
    }
    if not args.saved_only:
        combined["fit_wall_s"] = distribution(
            np.array([r["replay_wall_s"] for r in reports])
        )
        combined["fit_cpu_s"] = sum(r["replay_cpu_s"] for r in reports)
        combined["reused_clips"] = [ident for ident in chosen if ident in reused]
    for condition in ("saved", "replay"):
        if f"{condition}_coverage" in reports[0]:
            combined[f"{condition}_coverage"] = {
                field: {
                    measure: sum(
                        r[f"{condition}_coverage"]["validity"][field][measure]
                        for r in reports
                    )
                    for measure, value in reports[0][f"{condition}_coverage"][
                        "validity"
                    ][field].items()
                    if isinstance(value, int)
                }
                for field in ("root", "heading", "mesh")
            }
    dump(args.output / "summary.json", combined)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    provenance = sub.add_parser("pin")
    for field in (
        "benchmark",
        "v1",
        "split",
        "verified-log",
        "raw-sums",
        "body-models",
        "output",
    ):
        provenance.add_argument(f"--{field}", type=Path, required=True)
    replay = sub.add_parser("scan")
    for field in ("benchmark", "manifest", "body-models", "output"):
        replay.add_argument(f"--{field}", type=Path, required=True)
    replay.add_argument("--manifest-sha256", required=True)
    replay.add_argument(
        "--clip", action="append", help="Full video/clip ID; defaults to all 69 clips"
    )
    replay.add_argument(
        "--first",
        action="append",
        help="Process these selected clips first in argument order",
    )
    replay.add_argument(
        "--reuse-scan",
        type=Path,
        help="Reuse a completed replay with identical manifest, code and settings",
    )
    replay.add_argument(
        "--overrides",
        type=Path,
        help="JSON object overriding recorded placement fields",
    )
    replay.add_argument("--saved-only", action="store_true")
    args = parser.parse_args()
    if args.command == "pin":
        pin(args)
    elif args.command == "scan":
        scan(args)


if __name__ == "__main__":
    main()
