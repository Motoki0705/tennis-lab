"""Replay the pinned #2746 inputs through the production CPU linker."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import process_time
from typing import Any

import numpy as np
from src.tennis_scene.player_identity.descriptors import aggregate_samples, crop_quality
from src.tennis_scene.player_identity.export import write_identity_outputs
from src.tennis_scene.player_identity.linking import (
    ClipDescriptors,
    LinkingResult,
    link_players,
)
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    EXPLICIT_CLIP,
    FIXED,
    KPR_PROMPTED,
    WINDOW_CLUSTERING,
    PlayerIdentityLinkingConfig,
)

from src.tennis_scene.player_identity.meiji_benchmark import GROUND_TRUTH_SHA256
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

I2746 = Path(__file__).resolve().parents[1] / "run-i2746-cross-clip-player-id-ablation"
sys.dont_write_bytecode = True  # Keep the frozen run bundle free of generated files.
sys.path.insert(0, str(I2746))
from metrics import EvalNode, compute_cross_clip_pair_metrics  # noqa: E402

SCOPE = "meiji_4cam/video_000"
PROFILES = ("match_default", "open_set_safe", "match_high_occlusion", WINDOW_CLUSTERING)


def read_inputs(directory: Path, original: dict[str, Any]) -> tuple[dict[str, list[ClipDescriptors]], dict[str, str], dict[str, float]]:
    paths = {name: directory / f"{name}_cache.npz" for name in ("clip_reid", "kpr")}
    digests = {name: dual_sha256(path) for name, path in paths.items()}
    for name, digest in digests.items():
        if original["cache_provenance"][name]["stats"]["cache_npz_sha256"] != digest:
            raise ValueError(f"Frozen cache SHA-256 mismatch: {paths[name]}")
    provenance = json.loads((directory / "clip_reid_manifest.json").read_text())
    manifest = provenance["benchmark_manifest_sha256"]
    if manifest != original["benchmark_manifest_sha256"]:
        raise ValueError("Frozen clip cache manifest does not describe the #2746 benchmark")
    with np.load(paths["clip_reid"], allow_pickle=False) as clip, np.load(paths["kpr"], allow_pickle=False) as kpr:
        names = clip["clip_names"].tolist()
        if names != [f"clip_{i:03d}" for i in range(69)] or names != kpr["clip_names"].tolist():
            raise ValueError("Expected the same 69 clips in both frozen caches")
        stamps = {row["clip_name"]: row["global_start_sec"] for row in provenance["clips"]}
        mask = clip["crop_valid"]
        sharpness = np.clip(np.sqrt(np.maximum(clip["crop_blur_var"], 1.0) / 150.0), 0.25, 1.0)
        weight = np.where(mask, crop_quality(clip["crop_heights"], clip["crop_truncated"], clip["crop_max_iou"],
                                           clip["crop_kp_vis_ratio"], sharpness=sharpness), 0.0)
        packed = {
            CLIP_CACHED: (clip["embeddings"][..., None, :], mask[..., None], digests["clip_reid"]),
            KPR_PROMPTED: (kpr["emb_prompted"], kpr["vis_prompted"] & mask[..., None], digests["kpr"]),
        }
        descriptors, timing = {}, {}
        for encoder, (features, visible, identity) in packed.items():
            since = process_time()
            descriptors[encoder] = [
                ClipDescriptors(f"video_000/{name}", stamps[name],
                    aggregate_samples(np.arange(4, dtype=np.int32), ("cam0", "cam1", "cam2", "cam3"),
                                      encoder, identity, features[i], visible[i], weight[i]))
                for i, name in enumerate(names)
            ]
            timing[encoder] = elapsed(since)
    return descriptors, digests, timing


def elapsed(start: float) -> float:
    return round((process_time() - start) * 1000.0, 3)


def evaluate(result: LinkingResult, queries: list[str], truth: dict[tuple[str, int], str]) -> dict[str, Any]:
    nodes = [
        EvalNode(i, clip, link.track_id, truth[clip, link.track_id], link.global_player_id, link.status,
                 link.score, link.margin, clip)
        for i, clip in enumerate(queries) for link in result.links[clip] if (clip, link.track_id) in truth
    ]
    anchors = {link.global_player_id: truth[result.anchor_clip_id, link.track_id]
               for link in result.links[result.anchor_clip_id]}
    updates = result.updates
    metrics = compute_cross_clip_pair_metrics(nodes)
    return {
        "pure_nodes": len(nodes),
        "pair_f1": metrics["cross_clip_pair_f1"], "fmr": metrics["false_merge_rate"],
        "tp": metrics["tp_pairs"], "fp": metrics["fp_pairs"], "fn": metrics["fn_pairs"],
        "gallery_updates": len(updates),
        "wrong_updates": sum(truth.get((u.clip_id, u.track_id)) != anchors[u.global_player_id] for u in updates),
    }


def replay(cache: Path, output: Path) -> dict[str, Any]:
    original = json.loads((I2746 / "metrics.json").read_text())
    gt = read_pinned_json(I2746 / "gt_cross_clip.json", GROUND_TRUTH_SHA256)
    truth = {(f"video_000/{clip}", int(p["local_player_id"])): p["gt_global_player_id"]
             for clip, entries in gt["clips"].items() for p in entries["players"]
             if p["status"] == "confirmed" and p["purity"] == "pure"}
    descriptors, hashes, aggregation = read_inputs(cache, original)
    split = original["split"]
    anchor_id = f"video_000/{split['warmup_clip_name']}"
    report: dict[str, Any] = {"cache_sha256": hashes, "aggregation_cpu_ms": aggregation, "presets": {}}
    for name in PROFILES:
        config = (
            PlayerIdentityLinkingConfig(update_mode=FIXED, scope_mode=WINDOW_CLUSTERING)
            if name == WINDOW_CLUSTERING else PlayerIdentityLinkingConfig.preset(name)
        )
        config = replace(config, init_mode=EXPLICIT_CLIP, clip_id=anchor_id)
        full = descriptors[config.encoder]
        by_id = {clip.clip_id: clip for clip in full}
        since = process_time()
        combined = link_players(full, config, identity_scope=SCOPE)
        full_ms = elapsed(since)
        digests = write_identity_outputs(output / name, combined, config, base_manifest_sha256=original["benchmark_manifest_sha256"])
        report["presets"][name] = {"all_69_solver_cpu_ms": full_ms, "sidecars": vars(digests)}
        for partition in ("dev", "test"):
            queries = [f"video_000/{clip}" for clip in split[f"{partition}_clip_names"]]
            clips = [by_id[clip] for clip in [anchor_id, *queries]]
            since = process_time()
            result = link_players(clips, config, identity_scope=SCOPE)
            split_ms = elapsed(since)
            metrics = {"solver_cpu_ms": split_ms, **evaluate(result, queries, truth)}
            if name == "open_set_safe":
                total, false_accepts = 0, 0
                since = process_time()
                for omitted in range(4):
                    reduced = replace(clips[0], appearance=clips[0].appearance.take([p for p in range(4) if p != omitted]))
                    loo = link_players([reduced, *clips[1:]], config, identity_scope=SCOPE)
                    held_out = truth[anchor_id, omitted]
                    for clip in queries:
                        for link in loo.links[clip]:
                            if truth.get((clip, link.track_id)) == held_out:
                                total += 1
                                false_accepts += link.status == "accepted"
                metrics.update(unregistered=total, false_accepts=false_accepts, leave_one_out_cpu_ms=elapsed(since))
            report["presets"][name][partition] = metrics
    write_json_atomic(output / "metrics.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.cache, args.output)["presets"]
    print(json.dumps(result, indent=2))
    expected = {
        "match_default": {"pair_f1": 1.0, "fmr": 0.0, "wrong_updates": 0},
        "open_set_safe": {"unregistered": 135, "false_accepts": 0},
        "match_high_occlusion": {"pair_f1": 0.969711, "fmr": 0.0},
        WINDOW_CLUSTERING: {"pair_f1": 0.854701, "fmr": 0.0},
    }
    for name, metrics in expected.items():
        for metric, value in metrics.items():
            actual = result[name]["test"][metric]
            if actual != value:
                raise ValueError(f"{name} {metric}: expected {value}, got {actual}")
    if result["match_default"]["dev"]["wrong_updates"] != 0:
        raise ValueError("match_default dev expected no wrong gallery updates")
    if (result["open_set_safe"]["dev"]["unregistered"], result["open_set_safe"]["dev"]["false_accepts"]) != (136, 0):
        raise ValueError("open_set_safe dev expected 0/136 false accepts")
    window_dev = result[WINDOW_CLUSTERING]["dev"]
    if (window_dev["pair_f1"], window_dev["fmr"]) != (0.932191, 0.0):
        raise ValueError(f"{WINDOW_CLUSTERING} dev expected Pair F1 0.932191 and FMR 0")


if __name__ == "__main__":
    main()
