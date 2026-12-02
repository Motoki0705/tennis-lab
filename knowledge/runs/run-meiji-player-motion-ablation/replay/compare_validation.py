"""Score the pinned validation clips with the production comparison components."""

import argparse
import json
from dataclasses import replace
from hashlib import file_digest
from hashlib import sha256 as hash_bytes
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.player_motion_refinement.__main__ import CONFIGURATIONS
from src.tennis_scene.player_motion_refinement.artificial import (
    CONTEXT_FRAMES,
    DEFAULT_SEED,
    GAP_FRAMES,
    _corrupt,
    _jumps,
    _window_inputs,
    artificial_windows,
)
from src.tennis_scene.player_motion_refinement.component import refine_player_motion
from src.tennis_scene.player_motion_refinement.contracts import (
    A2_STRENGTHS_S4,
    A2_WINDOWS_S,
    GPConfig,
    HeadingWindowConfig,
    OneEuroConfig,
)
from src.tennis_scene.player_motion_refinement.geometry import load_geometry
from src.tennis_scene.player_motion_refinement.heading import MIN_AXIS_PROJECTION
from src.tennis_scene.player_motion_refinement.metrics import (
    distribution,
    fixed_reprojection,
    natural_metrics,
    refinement_delays,
    reprojection_metrics,
)
from src.tennis_scene.player_motion_refinement.refine import refine_state
from src.tennis_scene.player_motion_refinement.v5_replay import (
    BENCHMARK_SHA256,
    EVALUATION_SHA256,
    FACES_SHA256,
    load_replay,
    read_manifest,
)
from src.utils.io import json_value, write_json_atomic

from validation_metrics import (
    audit_gaps,
    check_prohibited,
    error_deg,
    heading_reference,
    opposite_episodes,
    physical_heading,
    review_d0_jumps,
    strong_turns,
    summarize_turns,
    turn_following,
)


D0_FILES = {
    "episodes.json": "31b4b6a2d0b436e01b745245d0c088d0ac1bf17c4ad98d530483797b3fbf3360",
    "player-frames.npz": "119b49eeac31061bfc5c98a6ff2d8fb98c0956fb12ab92f6ea407e6d18628e13",
    "windows.json": "bd6a82c9b90e6f2b164dea9d01c41b2b2be745ef0289fd5aa46148a06b05d320",
}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def config_grid():
    choices = dict(CONFIGURATIONS)
    for cutoff, beta in product((0.5, 1.0, 2.0), (0.35, 0.7)):
        if (cutoff, beta) != (1.0, 0.7):
            choices[f"E1_{cutoff:g}Hz_beta{beta:g}"] = replace(
                choices["E1"], one_euro=OneEuroConfig(cutoff, beta)
            )
    for window, strength in product(A2_WINDOWS_S, A2_STRENGTHS_S4):
        if (window, strength) != (0.15, 4e-6):
            choices[f"E2_{window:.2f}s_{strength:g}"] = replace(
                choices["E2"], window=HeadingWindowConfig(window, strength)
            )
    for context, length in product((3, 6), (0.04, 0.08, 0.12)):
        if (context, length) != (6, 0.08):
            choices[f"E5_{context}f_{length:.2f}s"] = replace(
                choices["E5"], gp=GPConfig(context, length)
            )
    return choices


def d0_tables(d0_root, allowed):
    for name, digest in D0_FILES.items():
        if sha256(d0_root / name) != digest:
            raise ValueError(f"Unexpected D0 {name}")
    episodes = json.loads((d0_root / "episodes.json").read_text())
    tuning = {
        row["clip_id"] for row in json.loads((d0_root / "windows.json").read_text())
    }
    with np.load(d0_root / "player-frames.npz", allow_pickle=False) as source:
        table = {
            key: source[key]
            for key in (
                "clip_id",
                "player_id",
                "frame",
                "clip_t_s",
                "source_frames",
                "body_segment",
                "mesh_valid",
                "reference_rad",
                "reference_strong",
                "global_id",
                "exit_proxy",
                "frame_ambiguous",
                "id_ambiguous",
                "fragment_join",
                "swap_suspect",
                "swap_neither_inlier",
            )
        }
    if (
        set(table["clip_id"]) != allowed
        or set(episodes) != allowed
        or len(tuning) != 6
        or not tuning <= allowed
    ):
        raise ValueError("D0 evidence differs from the frozen validation split")
    return table, episodes, tuning


def join_d0(clip, table):
    timeline = clip.inputs.support.timeline
    shape = (len(clip.inputs.player_ids), len(timeline.frames))
    select = table["clip_id"] == timeline.clip_id
    result = {
        name: value[select].reshape(*shape, *value.shape[1:])
        for name, value in table.items()
        if name != "clip_id"
    }
    for actual, expected in (
        (result["player_id"], np.broadcast_to(clip.inputs.player_ids[:, None], shape)),
        (result["frame"], np.broadcast_to(timeline.frames, shape)),
        (
            result["source_frames"],
            np.broadcast_to(timeline.source_frames, (*shape, len(timeline.camera_ids))),
        ),
        (result["mesh_valid"], clip.inputs.raw.mesh_valid),
        (result["global_id"], clip.inputs.support.tracks.global_id),
        (result["body_segment"], clip.inputs.support.tracks.body_segment),
    ):
        if not np.array_equal(actual, expected):
            raise ValueError(f"D0 and replay axes disagree for {timeline.clip_id}")
    if not np.allclose(result["clip_t_s"], timeline.time_s[None], rtol=0, atol=1e-9):
        raise ValueError("D0 and replay timestamps disagree")
    result["ambiguous"] = result["frame_ambiguous"] | result["id_ambiguous"]
    result["lr_suspect"] = (result["swap_suspect"] & result["swap_neither_inlier"]).any(
        axis=(-2, -1)
    )
    return result


def synthetic_sweep(clip, windows, config):
    """Only the affected outputs of each tuning axis, on the same injections as CLI."""
    start = CONTEXT_FRAMES + 1
    heading_axis = config.gap == "none"
    groups = (
        (("heading_spike", 1), ("heading_reversal", 1))
        if heading_axis
        else tuple(("all_missing", status) for status in GAP_FRAMES)
    )
    values = {
        f"{kind}/{length}": {
            "errors": [],
            "jumps": [],
            "future": [],
            "filled": 0,
            "target": 0,
        }
        for kind, length in groups
    }
    for window in windows:
        saved, support = _window_inputs(clip, window)
        player_id = int(clip.inputs.player_ids[window.player])
        key = f"{DEFAULT_SEED}:{support.timeline.clip_id}:{player_id}:{window.start}"
        sign = (-1, 1)[hash_bytes(key.encode()).digest()[0] % 2]
        for kind, length in groups:
            stop = start + length
            target = slice(start, stop)
            state = refine_state(_corrupt(saved, kind, target, sign), support, config)
            row = values[f"{kind}/{length}"]
            row["target"] += length
            row["filled"] += int(state.mesh_valid[0, target].sum())
            if heading_axis:
                a = state.rotation[0, target, :2, 2]
                b = saved.rotation[0, target, :2, 2]
                row["errors"].extend(
                    error_deg(
                        np.arctan2(a[:, 1], a[:, 0]), np.arctan2(b[:, 1], b[:, 0])
                    )
                )
                continue
            eligible = start + np.flatnonzero(state.root.valid[0, target])
            row["errors"].extend(
                np.linalg.norm(
                    state.root_m[0, eligible] - saved.root_m[0, eligible], axis=-1
                )
            )
            speed_jump, _ = _jumps(
                state.root_m[0],
                state.rotation[0],
                state.root.valid[0],
                state.heading.valid[0],
                support.timeline.time_s,
                start,
                stop,
            )
            row["jumps"].extend(speed_jump)
            row["future"].extend(
                refinement_delays(
                    support.timeline, state.root, np.zeros_like(eligible), eligible
                )
            )
    return {
        label: {
            "heading_error_deg" if heading_axis else "root_error_m": distribution(
                np.array(row["errors"])
            ),
            "boundary_velocity_jump_m_s": distribution(np.array(row["jumps"])),
            "root_additional_future_max_s": max(row["future"], default=0.0),
            "mesh_filled": row["filled"],
            "mesh_target": row["target"],
        }
        for label, row in values.items()
    }


def compare(clip, model, choices, d0, episodes):
    heading_ref, strong = heading_reference(clip)
    support = clip.inputs.support
    timeline = support.timeline
    pairs = support.tracks.continuous_pairs(timeline)
    turns = strong_turns(heading_ref, strong, pairs, timeline.time_s, timeline.fps)
    windows = artificial_windows(clip)
    if not windows:
        raise ValueError("Expected at least one artificial window per validation clip")
    cli_windows = {(w.player, w.start, w.stop) for w in windows}
    d0_windows = {
        (w["player_index"], w["start"], w["stop"])
        for w in episodes["injection_windows"]
    }
    rows, all_residuals, all_headings, all_mesh = {}, {}, {}, {}
    for name, config in choices.items():
        start = perf_counter()
        motion = refine_player_motion(clip.inputs, model, config)
        refine_s = perf_counter() - start
        if (
            motion.state.mesh_valid & ~clip.inputs.raw.mesh_valid
        ).any() and config.gap == "none":
            raise ValueError(f"Unexpected gap fill from {name}")
        if config.gap != "none":
            for outcome, orig, valid in (
                (
                    motion.state.root_m,
                    clip.inputs.saved.root_m,
                    clip.inputs.saved.root_valid,
                ),
                (
                    motion.state.rotation,
                    clip.inputs.saved.rotation,
                    clip.inputs.saved.heading_valid
                    & (
                        np.linalg.norm(clip.inputs.saved.rotation[..., :2, 2], axis=-1)
                        > MIN_AXIS_PROJECTION
                    ),
                ),
                (
                    motion.state.local_pose,
                    clip.inputs.saved.local_pose,
                    clip.inputs.saved.pose_valid,
                ),
            ):
                if not np.array_equal(outcome[valid], orig[valid]):
                    raise ValueError(f"Gap-only {name} changed a saved field")
        heading = physical_heading(motion)
        all_headings[name], all_mesh[name] = heading, motion.state.mesh_valid
        all_residuals[name] = fixed_reprojection(clip, motion)
        reproj_gained = distribution(
            all_residuals[name][motion.state.mesh_valid & ~motion.raw.mesh_valid]
        )
        track_mesh = motion.tracks.track_observed & (motion.tracks.global_id >= 0)
        scores = turn_following(motion, heading, turns)
        natural = natural_metrics(clip, motion)
        if name in CONFIGURATIONS:
            geom_errors = error_deg(heading, heading_ref)
            natural["opposite"] = opposite_episodes(
                heading, heading_ref, strong, pairs, timeline.fps, motion.player_ids
            )
            natural["d0_jumps"] = review_d0_jumps(
                motion, heading, heading_ref, strong, episodes["jumps"], d0
            )
            natural["strong_reference_difference_at_least_135_deg_frames"] = int(
                (strong & (geom_errors >= 135)).sum()
            )
        natural["mesh_availability_when_track_observed"] = {
            "frames": int(track_mesh.sum()),
            "mesh_frames": int((motion.state.mesh_valid & track_mesh).sum()),
        }
        natural["gap_audit"] = audit_gaps(motion, d0, episodes["gaps"])
        natural["gained_mesh_reprojection_px"] = reproj_gained
        natural["turns"] = scores
        natural["turn_following"] = summarize_turns(scores)
        synthetic = synthetic_sweep(clip, windows, config)
        rows[name] = {
            "natural": natural,
            "refinement_s": refine_s,
            "targeted_artificial": synthetic,
            "synthetic_prohibition_restored_frames": check_prohibited(
                clip, windows[0], config
            )
            if config.gap != "none"
            else None,
            "seconds_including_scoring": perf_counter() - start,
        }
        del motion
    common_2d = np.logical_and.reduce([np.isfinite(v) for v in all_residuals.values()])
    common_3d = np.logical_and.reduce([np.isfinite(v) for v in all_headings.values()])
    fixed_count = int((clip.inputs.raw.inlier_views & clip.observed_uv_valid).sum())
    baseline = all_headings["E0"]
    baseline_mesh = clip.inputs.raw.mesh_valid
    fixed_turn = np.logical_and.reduce(
        [
            [turn["available"] for turn in row["natural"]["turns"]]
            for row in rows.values()
        ]
    )
    storage = {}
    for name, row in rows.items():
        raw = row["natural"]
        matched = strong & baseline_mesh & common_3d
        reference_d0 = d0["reference_strong"] & baseline_mesh & common_3d
        reprojection = all_residuals[name]
        angle = all_headings[name]
        raw.update(
            {
                "reprojection": reprojection_metrics(
                    reprojection, common_2d, fixed_count
                ),
                "reference_heading_deg": distribution(
                    error_deg(angle[matched], heading_ref[matched])
                ),
                "reference_heading_paired_error_change_deg": distribution(
                    error_deg(angle[matched], heading_ref[matched])
                    - error_deg(baseline[matched], heading_ref[matched])
                ),
                "reference_heading_with_mesh_scored_frames": int(
                    (strong & all_mesh[name] & np.isfinite(angle)).sum()
                ),
                "d0_heading_deg_ear_or_eye": distribution(
                    error_deg(angle[reference_d0], d0["reference_rad"][reference_d0])
                ),
                "turn_following_common": summarize_turns(
                    [
                        event
                        for event, keep in zip(raw["turns"], fixed_turn, strict=True)
                        if keep
                    ]
                ),
            }
        )
        storage[f"heading_{name}"] = angle
    storage.update(
        reference_rad=heading_ref,
        reference_strong=strong,
        heading_common=strong & baseline_mesh & common_3d,
    )
    storage.update(
        reference_rad_d0=d0["reference_rad"], reference_strong_d0=d0["reference_strong"]
    )
    return {
        "clip_id": timeline.clip_id,
        "fps": timeline.fps,
        "players": clip.inputs.player_ids.tolist(),
        "benchmark_player_frames": int(baseline_mesh.size),
        "strong_reference_frames": int(strong.sum()),
        "basic_reference_frames": int(np.isfinite(heading_ref).sum()),
        "d0_reference_strong_frames": int(d0["reference_strong"].sum()),
        "number_common_turns": int(fixed_turn.sum()),
        "artificial_windows": {
            "cli": len(cli_windows),
            "d0": len(d0_windows),
            "shared": len(cli_windows & d0_windows),
        },
        "configurations": rows,
        "input": json_value(clip.inputs.provenance),
    }, storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d0", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--faces", type=Path, required=True)
    parser.add_argument(
        "--pilot", action="store_true", help="Compute the D0 pilot clip_033 only"
    )
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    started = perf_counter()
    manifest = read_manifest(benchmark, args.manifest)
    allowed = set(manifest["splits"]["val"])
    selected = allowed if not args.pilot else {"video_000/clip_033"}
    table, episodes, tuning = d0_tables(args.d0, allowed)
    choices = config_grid()
    torch.set_num_threads(2)
    commit, code_hash = (
        source_commit(),
        document_digest(source_digests(Path.cwd() / "src")),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    specification = cached_model = None
    clips = []
    for entry in manifest["clips"]:
        clip_id = entry["clip_id"]
        if clip_id not in selected:
            continue
        if entry["split"] != "val":
            raise ValueError("Only frozen validation clips may be opened")
        tick = perf_counter()
        clip = load_replay(benchmark, entry, args.tracks, commit, code_hash)
        if cached_model is None or clip.body_spec != specification:
            cached_model = load_geometry(
                clip.body_spec, args.faces.resolve(), expected_faces_sha256=FACES_SHA256
            )
            specification = clip.body_spec
        fixed_s = perf_counter() - tick
        run_choices = choices if clip_id in tuning else CONFIGURATIONS
        report, storage = compare(
            clip, cached_model, run_choices, join_d0(clip, table), episodes[clip_id]
        )
        report.update(input_and_model_s=fixed_s, elapsed_s=perf_counter() - tick)
        filename = Path(clip_id).name
        write_json_atomic(args.output / f"{filename}.json", report)
        np.savez_compressed(args.output / f"{filename}.npz", **storage)
        print(
            f"{clip_id}: {len(run_choices)} conditions in {report['elapsed_s']:.2f}s",
            flush=True,
        )
        clips.append(filename)
        del clip
    if len(clips) != len(selected):
        raise ValueError("Missing validation results")
    write_json_atomic(
        args.output / "metrics.json",
        {
            "split": "val",
            "clips": clips,
            "clip_ids": [c for c in manifest["splits"]["val"] if c in selected],
            "tuning_subset": sorted(tuning),
            "code_commit": commit,
            "code_sha256": code_hash,
            "evaluation_manifest_sha256": EVALUATION_SHA256,
            "benchmark_manifest_sha256": BENCHMARK_SHA256,
            "faces_sha256": FACES_SHA256,
            "d0_input_hashes": D0_FILES,
            "seed": DEFAULT_SEED,
            "conditions": json_value(choices),
            "elapsed_s": perf_counter() - started,
            "addendum_sha256": {
                name: sha256(Path(__file__).with_name(name))
                for name in (
                    Path(__file__).name,
                    "validation_metrics.py",
                )
            },
        },
    )


if __name__ == "__main__":
    main()
