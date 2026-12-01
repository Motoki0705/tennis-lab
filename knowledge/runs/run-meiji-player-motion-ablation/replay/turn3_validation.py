"""Score pinned validation clips with the #2874 reference and frozen E0–E6 settings."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import resource

import numpy as np
import torch

from compare_validation import d0_tables, join_d0, sha256, synthetic_sweep
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.player_motion_refinement.__main__ import CONFIGURATIONS
from src.tennis_scene.player_motion_refinement.artificial import artificial_windows
from src.tennis_scene.player_motion_refinement.component import refine_player_motion
from src.tennis_scene.player_motion_refinement.contracts import (
    GPConfig,
    HeadingWindowConfig,
    OneEuroConfig,
    Origin,
    source_breaks,
)
from src.tennis_scene.player_motion_refinement.geometry import load_geometry
from src.tennis_scene.player_motion_refinement.metrics import (
    fixed_reprojection,
    natural_metrics,
    reprojection_metrics,
    distribution,
)
from src.tennis_scene.player_motion_refinement.v5_replay import (
    BENCHMARK_SHA256,
    EVALUATION_SHA256,
    FACES_SHA256,
    load_replay,
    read_manifest,
)
from src.utils.io import json_value, write_json_atomic
from turn2_headings import count_errors, jump_rows, step_stats
from turn2_validation import AUDIT, AUDIT_SHA, TURN1_SUMMARY_SHA, read
from turn3_eval import validation_metrics as official
from validation_metrics import (
    audit_gaps,
    check_prohibited,
    error_deg,
    opposite_episodes,
    physical_heading,
    strong_turns,
    turn_following,
)

TURN2_SUMMARY_SHA = "fd48862dc339db02d26f200ec70db338a66779595aa1b8a716fb5e4e966cbb6e"
TUNING_FLAGS = {
    "one_euro_cutoff_hz": 2.0,
    "one_euro_beta": 0.7,
    "a2_window_s": 0.15,
    "a2_strength_s4": 1e-6,
    "gp_context_frames": 3,
    "gp_length_s": 0.08,
    "gp_noise_ratio": 0.01,
}


def specifications():
    p = TUNING_FLAGS
    return {
        name: replace(
            config,
            one_euro=OneEuroConfig(p["one_euro_cutoff_hz"], p["one_euro_beta"]),
            window=HeadingWindowConfig(p["a2_window_s"], p["a2_strength_s4"]),
            gp=GPConfig(p["gp_context_frames"], p["gp_length_s"], p["gp_noise_ratio"]),
        )
        for name, config in CONFIGURATIONS.items()
    }


def body_fields(motion):
    state = motion.state
    return {
        "root": state.root_m,
        "rotation": state.rotation,
        "pose": state.local_pose,
        "root_valid": state.root.valid,
        "heading_valid": state.heading.valid,
        "pose_valid": state.pose.valid,
        "mesh_valid": state.mesh_valid,
        "joints": motion.joints_court,
    }


def changes_outside_fill(motion, base):
    fields = (motion.state.root, motion.state.heading, motion.state.pose)
    fill = np.logical_or.reduce(
        [field.origin == Origin.interpolated for field in fields]
    )
    different = np.zeros_like(fill)
    breakdown = {}
    for name, value in body_fields(motion).items():
        changed = value != base[name]
        if changed.ndim > 2:
            changed = changed.any(axis=tuple(range(2, changed.ndim)))
        different |= changed
        breakdown[name] = int((changed & ~fill).sum())
    return {
        "checked_player_frames": int((~fill).sum()),
        "changed_player_frames": int((different & ~fill).sum()),
        "changes_by_field": breakdown,
    }


def angle_scores(clip, motion, angles, ref, strong, mask, turns, pairs):
    timeline = clip.inputs.support.timeline
    ids = clip.inputs.player_ids
    error = error_deg(angles, ref)
    available = mask & np.isfinite(angles)
    return {
        "eligible": int(mask.sum()),
        "scored": int(available.sum()),
        "severe_on_scored": {
            str(threshold): count_errors(
                error, available, pairs, ids, timeline.fps, threshold
            )
            for threshold in (90, 135)
        },
        "opposite_cases": opposite_episodes(
            angles,
            ref,
            mask,
            pairs,
            timeline.fps,
            ids,
        ),
        "opposite_cases_all_strong": sum(
            row["sustained_reversal_candidate"]
            for row in opposite_episodes(angles, ref, strong, pairs, timeline.fps, ids)
        ),
        "turn_events": turn_following(motion, angles, turns),
    }


def analyze(clip, model, columns, previous, d0, episodes, cases, configs):
    inputs = clip.inputs
    timeline = inputs.support.timeline
    pairs = inputs.support.tracks.continuous_pairs(timeline)
    fixed = inputs.raw.inlier_views & clip.observed_uv_valid
    reference = columns["reference_heading_rad"]
    score_mask = columns["heading_score_mask"]
    strong = columns["reference_heading_strong"]
    turns = strong_turns(reference, score_mask, pairs, timeline.time_s, timeline.fps)
    old_ref, old_mask = (previous[k] for k in ("reference_rad", "reference_strong"))
    old_turns = strong_turns(old_ref, old_mask, pairs, timeline.time_s, timeline.fps)
    windows = artificial_windows(clip)
    new, old, h, reproj, meshes = {}, {}, {}, {}, {}
    base_fields = None
    for name, cfg in configs.items():
        tick = perf_counter()
        motion = refine_player_motion(inputs, model, cfg)
        compute_s = perf_counter() - tick
        mesh = motion.state.mesh_valid
        angles = np.where(mesh, physical_heading(motion), np.nan)
        h[name], meshes[name] = angles, mesh
        reproj[name] = fixed_reprojection(clip, motion)
        if name == "E0":
            np.testing.assert_allclose(
                angles,
                np.where(inputs.raw.mesh_valid, previous["heading_E0"], np.nan),
                rtol=0,
                atol=1e-12,
            )
            base_fields = body_fields(motion)
        new[name] = {
            **angle_scores(
                clip, motion, angles, reference, strong, score_mask, turns, pairs
            ),
            "natural": natural_metrics(clip, motion),
            "seconds": compute_s,
        }
        old[name] = {
            "turn_events": turn_following(motion, angles, old_turns),
        }
        if name in ("E4", "E5", "E6"):
            new[name]["natural_gap_audit"] = audit_gaps(motion, d0, episodes["gaps"])
            new[name]["synthetic_prohibited"] = check_prohibited(clip, windows[0], cfg)
        if name in ("E4", "E5"):
            new[name]["outside_fill"] = changes_outside_fill(motion, base_fields)
        if name != "E6":
            new[name]["artificial_targeted"] = synthetic_sweep(clip, windows, cfg)
        del motion

    finite = {name: np.isfinite(angle) for name, angle in h.items()}
    available = np.logical_and.reduce(list(finite.values()))
    common = score_mask & available
    old_common = old_mask & inputs.raw.mesh_valid & available
    np.testing.assert_array_equal(old_common, previous["heading_common"])
    plotted = np.logical_and.reduce([np.isfinite(array) for array in reproj.values()])
    lines = {
        "reference_heading_rad": reference,
        "heading_score_mask": score_mask,
        "reference_heading_strong": strong,
        "common": common,
        "old_common": old_common,
    }
    for name in configs:
        values = error_deg(h[name], reference)
        before = error_deg(h[name], old_ref)
        new[name].update(
            {
                "severe_common": {
                    str(t): count_errors(
                        values, common, pairs, inputs.player_ids, timeline.fps, t
                    )
                    for t in (90, 135)
                },
                "heading_scored_new_missing": int(
                    (score_mask & finite["E0"] & ~finite[name]).sum()
                ),
                "heading_scored_recovered": int(
                    (score_mask & ~finite["E0"] & finite[name]).sum()
                ),
                "heading_summary": distribution(values[common]),
                "strata": official.strata(columns, h[name], common),
                "reprojection": reprojection_metrics(
                    reproj[name], plotted, int(fixed.sum())
                ),
                "new_missing_fixed_points": int(
                    (np.isfinite(reproj["E0"]) & ~np.isfinite(reproj[name])).sum()
                ),
            }
        )
        old[name]["heading_summary"] = distribution(before[old_common])
        lines[f"heading_error_{name}_deg"] = values[common]
        lines[f"old_heading_error_{name}_deg"] = before[old_common]

    scored_cases = []
    for case in cases:
        p = int(np.searchsorted(inputs.player_ids, case["player"]))
        endpoints = case["span_for_measurement"]
        supported = strong[p, endpoints]
        reference_delta = error_deg(
            reference[p, endpoints[0]], reference[p, endpoints[1]]
        )
        scored_cases.append(
            {
                **case,
                "provisional_strong_at_endpoints": case["strong_at_endpoints"],
                "provisional_reference_change_deg": case["reference_change_deg"],
                "strong_at_endpoints": supported.tolist(),
                "geometry_basic_at_endpoints": np.isfinite(
                    reference[p, endpoints]
                ).tolist(),
                "strong_frames_in_measurement_span": int(
                    strong[p, endpoints[0] : endpoints[1] + 1].sum()
                ),
                "reference_change_deg": float(reference_delta)
                if supported.all()
                else None,
                "score_at_endpoints": score_mask[p, endpoints].tolist(),
                "reasons_at_endpoints": columns["reference_heading_reason"][
                    p, endpoints
                ].tolist(),
                "swap_at_endpoints": columns["reference_lr_swap_suspected"][
                    p, endpoints
                ].tolist(),
            }
        )
    jumps = jump_rows(clip, scored_cases, h, reference, strong)
    tracks = inputs.support.tracks
    physical_links = (
        (tracks.body_segment[:, :-1] == tracks.body_segment[:, 1:])
        & (tracks.body_camera[:, :-1] == tracks.body_camera[:, 1:])
        & ~source_breaks(timeline)[None]
    )
    for row in jumps:
        p = int(np.searchsorted(inputs.player_ids, row["player"]))
        start, stop = row["start"], row["stop"]
        for name, angle in h.items():
            row["recovery"][name]["including_recovered"] = step_stats(
                angle[p], physical_links[p], start, stop
            )
            row["recovery"][name]["recovered_frames_in_window"] = int(
                (
                    meshes[name][p, start:stop] & ~inputs.raw.mesh_valid[p, start:stop]
                ).sum()
            )
    return {
        "conditions": new,
        "provisional_conditions": old,
        "strong_turns": len(turns),
        "provisional_strong_turns": len(old_turns),
        "heading_score_mask_rows": int(score_mask.sum()),
        "common_heading_frames": int(common.sum()),
        "old_reference_strong": int(old_mask.sum()),
        "old_common_heading_frames": int(old_common.sum()),
        "jumps": jumps,
        "fps": timeline.fps,
        "old_mask_retained": int((score_mask & old_mask).sum()),
        "old_mask_removed": int((old_mask & ~score_mask).sum()),
        "old_mask_added": int((score_mask & ~old_mask).sum()),
        "windows": len(windows),
    }, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "previous",
        "benchmark",
        "tracks",
        "faces",
        "d0",
        "trace",
        "reference",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--clip", action="append", help="Validation-only smoke subset")
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = perf_counter()
    benchmark = args.benchmark.resolve()
    manifest = read_manifest(benchmark, args.previous / "evaluation-manifest.json")
    val = manifest["splits"]["val"]
    allowed = set(val)
    selected = args.clip if args.clip is not None else val
    if not set(selected) <= allowed or len(set(selected)) != len(selected):
        raise ValueError("Only the frozen validation clip set can be opened")
    audit = read(AUDIT, AUDIT_SHA)
    module = official.reference_module(args.reference.resolve())
    reference_contract = {
        "pr": 2874,
        "head": official.REFERENCE_HEAD,
        "mask_contract_commit": official.MASK_CONTRACT_HEAD,
        "heading_py_sha256": official.REFERENCE_MODULE_SHA,
        "readme_sha256": official.REFERENCE_README_SHA,
        "face_rule": module.FaceRule.NOSE_EARS.value,
        "scoring_mask": "heading_score_mask",
        "strong": "reference_heading_strong",
    }
    prior = read(args.previous / "comparison-summary.json", TURN1_SUMMARY_SHA)
    turn2_root = args.previous / "turn2"
    turn2 = read(turn2_root / "summary.json", TURN2_SUMMARY_SHA)
    d0, dependent, _ = d0_tables(args.d0, allowed)
    configs = specifications()
    for name, cfg in turn2["settings"].items():
        assert all(
            json_value(configs[name])[key] == cfg[key]
            for key in (
                "heading",
                "gap",
                "gap_limit_s",
                "min_forward_projection",
            )
        ), name
        field = {"E1": "one_euro", "E2": "window", "E5": "gp"}.get(name)
        if field and json_value(configs[name])[field] != cfg[field]:
            raise ValueError(f"Turn 2 selected configuration differs for {name}")
    digest = document_digest(source_digests(Path.cwd() / "src"))
    commit = source_commit()
    args.output.mkdir(parents=True, exist_ok=False)
    geometry = specification = None
    clips, arrays = [], []
    for entry in manifest["clips"]:
        ident = entry["clip_id"]
        if ident not in selected:
            continue
        if entry["split"] != "val":
            raise ValueError("Evaluation entry is outside validation")
        tick = perf_counter()
        tag = Path(ident).name
        clip = load_replay(benchmark, entry, args.tracks, commit, digest)
        if geometry is None or clip.body_spec != specification:
            geometry = load_geometry(
                clip.body_spec, args.faces.resolve(), expected_faces_sha256=FACES_SHA256
            )
            specification = clip.body_spec
        cols, record = official.heading_reference(
            clip,
            entry,
            args.trace / tag / "stages.npz",
            audit["trace_files"][ident],
            audit,
            module,
        )
        arrays.append(record)
        cases = [c for c in prior["d0_jumps"]["E0"] if c["clip_id"] == ident]
        prior_headings = args.previous / "grid-v2" / f"{tag}.npz"
        with np.load(prior_headings, allow_pickle=False) as previous:
            data, stored = analyze(
                clip,
                geometry,
                cols,
                previous,
                join_d0(clip, d0),
                dependent[ident],
                cases,
                configs,
            )
        data.update(
            clip_id=ident,
            input=json_value(clip.inputs.provenance),
            prior_heading_arrays_sha256=sha256(prior_headings),
            elapsed_s=perf_counter() - tick,
        )
        write_json_atomic(args.output / f"{tag}.json", data)
        np.savez_compressed(args.output / f"{tag}.npz", **stored)
        clips.append(ident)
        print(
            f"{ident}: {record['score_mask']} scored rows, "
            f"{data['common_heading_frames']} common, {data['elapsed_s']:.2f} s",
            flush=True,
        )
        del clip
    if len(clips) != len(selected):
        raise ValueError("Incomplete validation clips")
    agreed_mask_rows = sum(row["score_mask"] for row in arrays)
    if set(selected) == allowed and agreed_mask_rows != 28_483:
        raise ValueError(
            f"Formal mask row count {agreed_mask_rows} differs from #2874 validation"
        )
    write_json_atomic(
        args.output / "heading-array-sha256.json",
        {
            "definition": official.ARRAY_HASH_DEFINITION,
            "reference": reference_contract,
            "clips": arrays,
        },
    )
    write_json_atomic(
        args.output / "metrics.json",
        {
            "split": "val",
            "clip_ids": clips,
            "code_commit": commit,
            "code_sha256": digest,
            "benchmark_manifest_sha256": BENCHMARK_SHA256,
            "evaluation_manifest_sha256": EVALUATION_SHA256,
            "faces_sha256": FACES_SHA256,
            "configurations": json_value(configs),
            "tuning_flags": TUNING_FLAGS,
            "seed": 2743,
            "device": "cpu",
            "torch_threads": 2,
            "turn1_summary_sha256": TURN1_SUMMARY_SHA,
            "turn2_summary_sha256": TURN2_SUMMARY_SHA,
            "stage_audit_sha256": AUDIT_SHA,
            "reference": reference_contract,
            "source_sha256": {
                str(path.relative_to(Path(__file__).resolve().parent)): sha256(path)
                for path in (
                    Path(__file__).resolve(),
                    Path(official.__file__).resolve(),
                    *[
                        Path(__file__).resolve().with_name(name)
                        for name in (
                            "turn2_headings.py",
                            "turn2_validation.py",
                            "compare_validation.py",
                            "validation_metrics.py",
                        )
                    ],
                )
            },
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "elapsed_s": perf_counter() - started,
        },
    )


if __name__ == "__main__":
    main()
