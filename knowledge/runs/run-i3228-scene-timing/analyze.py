"""Collect CPU timings and compute overlap from the completed local recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from schedule import workload

BUNDLE = Path(__file__).resolve().parent
CONDITION = json.loads((BUNDLE / "condition.json").read_text())
CLOCKS = ("wall_s", "thread_cpu_s", "process_cpu_s")
MODELS = {
    "person_detection": "dino",
    "person_pose_features": "vitpose",
    "person_appearance_features": "clip_observation",
    "hmr2_features": "hmr2",
    "multiview/hmr2_features": "multiview_hmr2",
}

PROFILE_TARGETS = {
    "standard": {
        "player_triangulation": ("triangulate_points (",),
        "person_tracking": ("PersonTrackingModule.process (",),
        "player_selection": ("PlayerSelectionModule.process_with_models (",),
        "body_placement": ("BodyPlacementModule.process_with_models (",),
        "court_input": ("SharedCourtAssembler.assemble (",),
        "scene_export": ("export_scene (",),
        "store_publish": ("ClipStore.publish (",),
        "store_load": ("ClipStore.load (",),
    },
    "multiview": {
        "multiview_pose": ("/multiview_pose/reconstruct.py:", "reconstruct ("),
        "multiview_tracking": ("track_store (",),
        "multiview_prepare": ("prepare_store (",),
        "multiview_placement": ("BodyPlacementModule.process_with_models (",),
    },
    "host": {
        "dino_resize_normalize": ("preprocess_frame (", "/dino/architecture.py:"),
        "person_crop": ("iter_frame_person_crops (",),
        "appearance_crop": ("iter_appearance_crops (",),
        "heatmap_decode": ("keypoints_from_heatmaps (",),
        "video_decode": ("OpenCVVideoFrameReader.__iter__ (",),
    },
    "publication": {
        "dataset_marker": ("publish_annotation (",),
        "progress": ("VideoBatchProgress.flush (",),
    },
}
LIBRARIES = (
    "/site-packages/numpy",
    "/site-packages/scipy",
    "/site-packages/torch",
    "/site-packages/cv2",
    "libopenblas",
    "libtorch",
    "libgomp",
    "libm.so",
)
IO_FRAMES = (
    "dual_sha256",
    "zipfile.py:",
    "zipfile/",
    "libz.so",
    "zlib",
    "_hashlib",
    "_npyio_impl.py:",
    "_format_impl.py:",
    "/json/encoder.py:",
    "/json/decoder.py:",
    "/_json.",
    "write_json_atomic",
    "save_json_atomic",
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clocks(*rows):
    return {key: sum(row.get(key, 0.0) for row in rows) for key in CLOCKS}


def reduce_clocks(total, *parts):
    values = {
        key: total.get(key, 0.0) - sum(row.get(key, 0.0) for row in parts)
        for key in CLOCKS
    }
    if min(values.values()) < -1e-5:
        raise ValueError(f"Recording spans overlap unexpectedly: {values}")
    return {key: max(value, 0.0) for key, value in values.items()}


def require_cpu(row, *, flag="cuda_initialized", visibility=True):
    if row[flag] is not False or (visibility and row["cuda_visible_devices"] != ""):
        raise ValueError("Expected an uninitialized and hidden CUDA runtime")
    if row.get("main_commit", CONDITION["main_commit"]) != CONDITION["main_commit"]:
        raise ValueError("Result came from a different main revision")


def compare_shape(found, expected):
    if set(found) != set(expected):
        raise ValueError(f"Incomplete clip selection: {list(found)}")


def node_times(timings, progress):
    grouped = defaultdict(list)
    for name, row in timings.items():
        if "compute" not in row:
            continue
        stage = name.split("/", 1)[0]
        reads = clocks(
            *(value for kind, value in row.items() if kind.startswith("load:"))
        )
        receipts = clocks(progress[f"{name}/begin"], progress[f"{name}/end"])
        grouped[stage].append(
            {
                "compute": clocks(row["compute"]),
                "read_input": reads,
                "assemble": clocks(row["input_assembly"]),
                "publish_component": clocks(row["store_publish"]),
                "read_back": clocks(row["store_load"]),
                "export": clocks(row.get("export", {})),
                "progress": receipts,
                "peak_rss_b": row["compute"]["process_peak_rss_bytes"],
                "parity": row["parity"],
            }
        )
    result = {}
    for stage, entries in grouped.items():
        data = {
            key: clocks(*(entry[key] for entry in entries))
            for key in (
                "compute",
                "read_input",
                "assemble",
                "publish_component",
                "read_back",
                "export",
                "progress",
            )
        }
        result[stage] = {
            **data,
            "service": clocks(
                *(
                    data[key]
                    for key in (
                        "compute",
                        "read_input",
                        "assemble",
                        "publish_component",
                        "progress",
                    )
                )
            ),
            "peak_rss_b": max(entry["peak_rss_b"] for entry in entries),
            "parity": [
                {
                    "status": entry["parity"]["status"],
                    "artifact_id": entry["parity"]
                    .get("reference", {})
                    .get("artifact_id"),
                    "metadata_equal": entry["parity"].get("metadata_equal"),
                    "arrays_changed": entry["parity"].get("arrays_changed"),
                    "arrays_count": entry["parity"].get("arrays_count"),
                }
                for entry in entries
            ],
        }
    return result


def host_times(raw):
    grouped = defaultdict(list)
    for name, result in raw.items():
        stage = name if name.startswith("multiview/") else name.split("/", 1)[0]
        model = MODELS[stage]
        s = result["inclusive_spans"]
        excluded = ["inference/all", "model_load/all", "transfer/input_to_device"]
        if model == "dino":
            # decode_boxes contains the device-to-host span.
            excluded.append("postprocess/decode_boxes")
            device_post = s["postprocess/decode_boxes"]
        else:
            excluded.extend(("transfer/output_to_host", "transfer/heatmap_to_host"))
            device_post = s.get("postprocess/normalize_features", {})
        host_decode = s.get("postprocess/decode_heatmaps", {})
        if model == "vitpose":
            excluded.append("postprocess/decode_heatmaps")
        if model == "clip_observation":
            excluded.extend(("preprocess/all", "postprocess/normalize_features"))
        dispatch_host = reduce_clocks(
            s["batch_dispatch/model_call"], *(s.get(key, {}) for key in excluded)
        )
        grouped[model].append(
            {
                "items": result["items"],
                "batches": sum(result["batch_counts"].values()),
                "peak_rss_b": result["replay"]["process_peak_rss_bytes"],
                "pre": clocks(
                    s["preprocess/open_batch"],
                    s["preprocess/consume_input"],
                    dispatch_host,
                ),
                "post": clocks(
                    host_decode, s["postprocess/finish"], s["postprocess/scatter"]
                ),
                "decode": clocks(s.get("decode/all", {}), s.get("video_read/all", {})),
                "resize_and_crop": clocks(
                    *(
                        s.get(key, {})
                        for key in (
                            "preprocess/resize_and_normalize",
                            "preprocess/pose_resize",
                            "preprocess/person_crop",
                            "preprocess/crop",
                        )
                    )
                ),
                "heatmap_decode": clocks(host_decode),
                "writeback": clocks(s["postprocess/finish"], s["postprocess/scatter"]),
                "device_post_cpu_proxy": clocks(device_post),
                "replay": clocks(result["replay"]),
            }
        )
    return {
        model: {
            **{key: sum(row[key] for row in rows) for key in ("items", "batches")},
            **{
                key: clocks(*(row[key] for row in rows))
                for key in (
                    "pre",
                    "post",
                    "decode",
                    "resize_and_crop",
                    "heatmap_decode",
                    "writeback",
                    "device_post_cpu_proxy",
                    "replay",
                )
            },
            "peak_rss_b": max(row["peak_rss_b"] for row in rows),
        }
        for model, rows in grouped.items()
    }


def association_times(result):
    require_cpu(result)
    spans = result["split"]["inclusive_spans"]
    timing = result["timings"]
    host = result["split"]["host_without_forward"]
    before = clocks(
        *(spans[key] for key in ("decode/all", "preprocess/crop", "video_read/all"))
    )
    replaced = clocks(
        *(
            spans[key]
            for key in (
                "model_load/appearance",
                "model_unload/appearance",
                "preprocess/CLIP-ReID",
                "postprocess/normalize_features",
                "transfer/input_to_device",
                "transfer/output_to_host",
            )
        )
    )
    return {
        "pre": clocks(
            before,
            timing["input_assembly"],
            *(v for k, v in timing.items() if k.startswith("load:")),
        ),
        "post": clocks(reduce_clocks(host, before, replaced), timing["store_publish"]),
        "host_without_forward": clocks(host),
        "device_substitute_removed": replaced,
        "forward": clocks(result["split"]["forward"]),
        "items": result["appearance"]["recomputed_samples"],
        "peak_rss_b": timing["compute"]["process_peak_rss_bytes"],
        "parity": result["parity"],
    }


def multiview_times(data):
    return {
        "multiview_pose": clocks(
            data["pose_load"], data["pose_compute"], data["pose_publish"]
        ),
        "multiview_tracking": clocks(data["tracking"]),
        "multiview_prepare": clocks(
            *(
                value
                for key, value in data.items()
                if key.startswith("prepare_") and "wall_s" in value
            )
        ),
        "multiview_placement": clocks(
            data["placement_compute"],
            data["placement_load_gvhmr"],
            data["placement_assemble"],
            data["placement_storage"]["store_publish"],
        ),
        "multiview_assembly": clocks(
            data["scene_assemble_inputs"],
            data["scene_compute"],
            data["scene_storage"]["store_publish"],
        ),
        "multiview_export": clocks(data["scene_export"]),
        "peak_rss_b": max(
            value["process_peak_rss_bytes"]
            for value in data.values()
            if isinstance(value, dict) and "process_peak_rss_bytes" in value
        ),
        "parity": {key: value for key, value in data.items() if "parity" in key},
        "placement_parity": data["placement_storage"]["parity"],
        "scene_parity": data["scene_storage"]["parity"],
    }


def collect(root: Path, estimates):
    base, more = root / "measurements-v1", root / "host-v2"
    standard = load(base / "standard/environment.json")
    require_cpu(standard, flag="cuda_initialized_at_start")
    done = load(base / "standard/done.json")
    require_cpu(done, flag="cuda_initialized_at_end", visibility=False)
    mv = load(base / "multiview/done.json")
    front = load(more / "host/done.json")
    front_profile = load(more / "profile-host/done.json")
    clip_set = CONDITION["clips"]
    for flag in (mv, front):
        require_cpu(flag)
        compare_shape(flag["clips"], clip_set)
    compare_shape(done["clip_ids"], clip_set)
    require_cpu(front_profile)
    persist = load(root / "host-v1/persistence/timing.json")
    require_cpu(persist)
    identity = load(base / "identity/timing.json")
    require_cpu(identity)
    scale = {
        name: load(root / "scale-v1" / f"{name}.json")
        for name in ("player_triangulation", "body_placement")
    }
    for row in scale.values():
        require_cpu(row)
    result = {}
    for clip, frames in clip_set.items():
        progress = persist["progress"]["node_writes"][clip]
        nodes = node_times(load(base / "standard" / clip / "timing.json"), progress)
        host = host_times(load(more / "host" / clip / "timing.json"))
        association = association_times(
            load(base / "association" / clip / "result.json")
        )
        compare_shape(host, MODELS.values())
        if any(
            values["items"] != estimates[clip][model]["items"]
            for model, values in host.items()
        ):
            raise ValueError(
                f"Recorded host work differs from estimated GPU work for {clip}"
            )
        if association["items"] != estimates[clip]["clip_association"]["items"]:
            raise ValueError(f"Association crop counts differ for {clip}")
        progress_groups: Counter[str] = Counter()
        for key, times in progress.items():
            stem = key.split("/", 1)[0]
            group = MODELS.get(
                stem,
                {"player_association": "clip_association", "gvhmr": "gvhmr"}.get(stem),
            )
            if group:
                progress_groups[group] += times["wall_s"]
        result[clip] = {
            "frames": frames,
            "standard": nodes,
            "host": host,
            "association": association,
            "export": nodes["event_detection"]["export"],
            "publication": clocks(persist["publication"][clip]["publish_annotation"]),
            "standard_scene": persist["publication"][clip]["scene_artifact"],
            "standard_scene_archive_sha256": persist["publication"][clip][
                "scene_sha256"
            ],
            "progress": clocks(*progress.values()),
            "model_progress_wall_s": progress_groups,
            "multiview": multiview_times(
                load(base / "multiview" / clip / "timing.json")
            ),
        }
    return {
        "main_commit": CONDITION["main_commit"],
        "cuda_initialized": False,
        "cuda_visible_devices": "",
        "clips": result,
        "identity": {
            key: identity[key]
            for key in (
                "clips",
                "timing",
                "outputs",
                "tracking_sha256",
                "annotation_sha256",
            )
        },
        "scale": {
            stage: {
                key: row[key] for key in ("affinity", "memory_total_bytes", "threads")
            }
            | {
                "runs": [
                    {k: v for k, v in run.items() if k != "tasks"}
                    for run in row["runs"]
                ]
            }
            for stage, row in scale.items()
        },
        "receipts_sha256": {
            str(path.relative_to(root)): digest(path)
            for path in (
                base / "standard/environment.json",
                base / "standard/done.json",
                base / "standard/inputs.json",
                base / "multiview/done.json",
                base / "identity/timing.json",
                more / "host/done.json",
                more / "profile-host/done.json",
                root / "host-v1/persistence/timing.json",
                root / "scale-v1/player_triangulation.json",
                root / "scale-v1/body_placement.json",
            )
        },
        "measurement_heads": {
            "node_replay": standard["checkout_head"],
            "persistence_and_scaling": persist["head"],
            "host_replay": front["head"],
        },
        "host_load_avg": [front["cpu_load_at_start"], front["cpu_load_at_end"]],
        "node_load_avg": [standard["cpu_load_at_start"], done["cpu_load_at_end"]],
    }


def stack_class(frames):
    frames = [frame for frame in frames if " (/" in frame]
    leaf = frames[-1] if frames else ""
    near = frames[-4:]
    if any(token in frame for frame in near for token in IO_FRAMES):
        return "io"
    if any(token in leaf for token in LIBRARIES) and ".py:" not in leaf:
        return "numeric"
    if ".py:" in leaf or "/bin/python" in leaf or "/libpython" in leaf:
        owner = next((frame for frame in reversed(frames) if ".py:" in frame), "")
        return (
            "python_project"
            if any(part in owner for part in ("/src/", "/knowledge/runs/"))
            else "python_library"
        )
    if leaf.split(" (", 1)[0] in {
        "read",
        "write",
        "pread64",
        "lseek64",
        "fdatasync",
        "fsync",
    }:
        return "io"
    return "other"


def symbol(frame: str) -> str:
    name, _, path = frame.partition(" (")
    file = path.rsplit("/", 1)[-1].removesuffix(")").partition(":")[0]
    return f"{file}:{name}" if name and file else name


def profile_file(path, groups):
    classified = {group: Counter() for group in groups}
    functions = {group: Counter() for group in groups}
    solver_calls = Counter()
    all_samples = 0
    for line in path.read_text().splitlines():
        stack, count = line.rsplit(" ", 1)
        count = int(count)
        all_samples += count
        frames = stack.split(";")
        for group, markers in groups.items():
            if not all(any(marker in frame for frame in frames) for marker in markers):
                continue
            classified[group][stack_class(frames)] += count
            functions[group][symbol(frames[-1])] += count
            if group == "player_triangulation":
                for name in (
                    "least_squares",
                    "approx_derivative",
                    "solve_homogeneous_dlt",
                    "_reprojection_residual",
                ):
                    if any(frame.startswith(name + " (") for frame in frames):
                        solver_calls[name] += count
    if any(not values for values in classified.values()):
        raise ValueError(f"Missing profile target in {path}: {list(classified)}")
    return {
        "source_sha256": digest(path),
        "all_samples": all_samples,
        "groups": {
            group: {
                "samples": sum(values.values()),
                "classes": values,
                "top_leaf_symbols": functions[group].most_common(6),
            }
            for group, values in classified.items()
        },
        **({"triangulation_inclusive_samples": solver_calls} if solver_calls else {}),
    }


def save(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probes", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Use CUDA_VISIBLE_DEVICES= for CPU evidence aggregation")
    estimates = load(BUNDLE / "gpu-estimates.json")["clips"]
    result = collect(args.input, estimates)
    profiles = {}
    for group, targets in PROFILE_TARGETS.items():
        version = "host-v2" if group == "host" else "host-v1"
        profiles[group] = profile_file(args.input / version / f"{group}.raw", targets)
    measured_scales = {}
    if args.probes is not None:
        probes = {
            name: load(args.probes / f"{name}.json")
            for name in ("selection", "triangulation")
        }
        for probe in probes.values():
            require_cpu(probe)
        result["probes"] = probes
        measured = probes["selection"]["measurements"]
        trig = probes["triangulation"]["median_thread_cpu_s"]
        measured_scales = {
            "player_selection": measured["reused"]["wall_s"]
            / measured["first"]["wall_s"],
            "player_triangulation": trig["analytic"] / trig["finite_diff"],
        }
    schedules = workload(result["clips"], estimates, measured_scales=measured_scales)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (
        ("cpu-results", result),
        ("profiles", profiles),
        ("schedule-results", schedules),
    ):
        save(args.output / f"{name}.json", value)
    print(
        f"Verified {len(result['clips'])} clips, {result['identity']['clips']} linked clips, "
        f"{sum(profile['all_samples'] for profile in profiles.values())} samples"
    )


if __name__ == "__main__":
    main()
