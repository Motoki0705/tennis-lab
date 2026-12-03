"""Score the saved, preregistered test artifacts with the validation procedures."""

import argparse
import importlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import turn2_gaps
from compare_validation import sha256
from turn2_headings import count_errors, jump_rows
from turn2_validation import AUDIT, AUDIT_SHA, read
from turn3_aggregate import widest_future
from turn3_eval.validation_metrics import hash_array
from turn3_validation import body_fields, changes_outside_fill
from turn6_run import (
    ATTEMPT,
    BENCHMARK_SHA,
    CLI_OUT,
    CONDITIONS,
    DRAFT,
    DRAFT_SHA,
    EVAL_SHA,
    HEAD,
    MANIFEST,
    REF_OUT,
    ROOT,
    SRC_SHA,
)
from validation_metrics import (
    audit_gaps,
    check_prohibited,
    error_deg,
    opposite_episodes,
    physical_heading,
    review_d0_jumps,
    strong_turns,
    turn_following,
)

from src.tennis_scene import ball_event_labels, ball_event_schema
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.tennis_scene.player_motion_refinement.artificial import artificial_windows
from src.tennis_scene.player_motion_refinement.contracts import Origin
from src.tennis_scene.player_motion_refinement.metrics import (
    distribution,
    fixed_reprojection,
    reprojection_metrics,
)
from src.tennis_scene.player_motion_refinement.storage import read_motion
from src.tennis_scene.player_motion_refinement.v5_replay import (
    load_replay,
    read_manifest,
)
from src.utils.io import json_value, write_json_atomic

D0_FILES = {
    "diagnose.py": "4a999e30c3ddaacacb17bad088ace71332b984458cec846998af36acfdc57460",
    "episodes.py": "dcb4a170ec20def728493122df235a71e9b83e2773790279689cc0746396f300",
    "geometry.py": "ece8cf75c620d195f1c0be6e6d23d3b729bc2ab1e0c05e119ccb29a0e320db94",
    "inputs.py": "a7025b87d7eb324e7fbaae99656ec2e7d8feeec4d4c62d642b0e7a34553f6517",
    "observations.py": "ab91fc90bf54b04c1641ab29d764c8441ed42f0158027f4782e3305deeec1585",
}
FILL_METHODS = ("E4", "E5", "E6")


def d0_functions():
    directory = Path("knowledge/runs/run-i2743-player-motion-d0").resolve()
    for name, expected in D0_FILES.items():
        if sha256(directory / name) != expected:
            raise ValueError(f"D0 diagnostic source changed: {name}")
    sys.path.insert(0, str(directory))
    try:
        # D0 imported these v4 labels through re-exports. Main now owns them in
        # ball_event_labels. Preserve the original D0 diagnostics in this process.
        with patch.multiple(
            ball_event_schema,
            EVENT_CLASSES_V4=ball_event_labels.EVENT_CLASSES_V4,
            EVENT_STATUS=ball_event_labels.EVENT_STATUS,
            create=True,
        ):
            module = importlib.import_module("diagnose")
        archive = importlib.import_module("inputs")
        if (
            Path(module.__file__) != directory / "diagnose.py"
            or Path(archive.__file__) != directory / "inputs.py"
        ):
            raise ValueError("Expected the pinned D0 diagnostic")
    finally:
        sys.path.pop(0)

    def read_test_scene(root, entry):
        # The standalone D0 runner is validation-only. Feed its diagnostics
        # the pinned test archive after the comparison has been published.
        if entry["split"] != "test":
            raise ValueError("Expected a frozen test scene for the diagnostic")
        export = entry["scene"]
        path = (root / export["path"]).resolve()
        if not path.is_relative_to(root) or sha256(path) != export["sha256"]:
            raise ValueError(
                "D0 test diagnostic input disagrees with the frozen archive"
            )
        with np.load(path, allow_pickle=False) as saved:
            result = {key: saved[key] for key in archive.SCENE_FIELDS}
        if (
            result["fps"].item() != entry["fps"]
            or result["num_frames"].item() != entry["clip_frame_half_open"][1]
        ):
            raise ValueError("D0 test diagnostic timeline disagrees with the manifest")
        return result

    module.read_scene = read_test_scene
    return module


def d0_inputs(diagnose, benchmark, entry, stores, clip):
    # The compact CLI manifest pins selected fields from each complete ref.
    index = read(benchmark / entry["index"]["path"], entry["index"]["sha256"])
    components = {}
    for name, pin in entry["components"].items():
        actual = index["artifacts"][name]
        if any(actual[key] != value for key, value in pin.items()):
            raise ValueError(
                f"D0 component does not match its preregistered pin: {name}"
            )
        components[name] = actual
    table, _ = diagnose.clip_table(
        benchmark, {**entry, "components": components}, stores
    )
    inputs = clip.inputs
    timeline = inputs.support.timeline
    tracks = inputs.support.tracks
    for actual, expected in (
        (table["player_id"][:, 0], inputs.player_ids),
        (table["frame"][0], timeline.frames),
        (table["body_segment"], tracks.body_segment),
        (table["global_id"], tracks.global_id),
        (table["track_observed"], tracks.track_observed),
        (table["fragment_join"], tracks.fragment_join),
        (table["mesh_valid"], inputs.raw.mesh_valid),
    ):
        np.testing.assert_array_equal(actual, expected)
    gaps = diagnose.mesh_episodes(table, timeline.fps, inputs.player_ids)
    jumps = diagnose.jump_episodes(table, timeline.fps, inputs.player_ids)
    selected = {key: table[key] for key in ("global_id", "fragment_join", "exit_proxy")}
    selected["ambiguous"] = table["frame_ambiguous"] | table["id_ambiguous"]
    selected["lr_suspect"] = (table["swap_suspect"] & table["swap_neither_inlier"]).any(
        axis=(-2, -1)
    )
    return selected, gaps, jumps


def frozen_reference(metadata, clip):
    inputs = clip.inputs
    timeline = inputs.support.timeline
    if metadata["raw_player_ids"] != inputs.player_ids.tolist() or metadata[
        "frames"
    ] != [int(timeline.frames[0]), int(timeline.frames[-1])]:
        raise ValueError("Reference rows do not match the published clip")
    path = REF_OUT / f"{Path(timeline.clip_id).name}.npz"
    if sha256(path) != metadata["npz_sha256"]:
        raise ValueError("Frozen test reference NPZ changed")
    names = ("reference_heading_rad", "heading_score_mask")
    with np.load(path, allow_pickle=False) as arrays:
        values = tuple(arrays[key] for key in names)
    for name, array in zip(names, values, strict=True):
        if hash_array(array, metadata[name]["dtype"]) != metadata[name]:
            raise ValueError(f"Frozen array SHA-256 mismatch: {name}")
    return values


def saved_condition(directory, condition, clip):
    path = (directory / condition["store"]).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Saved clip reference escapes the published directory")
    ref = ArtifactRef(**condition["artifact"])
    motion = read_motion(path, ref)
    if (
        motion.provenance != clip.inputs.provenance
        or json_value(motion.config) != condition["config"]
    ):
        raise ValueError("Saved motion provenance or configuration differs")
    timeline = clip.inputs.support.timeline
    for a, b in (
        (motion.player_ids, clip.inputs.player_ids),
        (motion.timeline.frames, timeline.frames),
        (motion.timeline.time_s, timeline.time_s),
        (motion.timeline.source_frames, timeline.source_frames),
        (motion.tracks.body_segment, clip.inputs.support.tracks.body_segment),
        (motion.raw.mesh_valid, clip.inputs.raw.mesh_valid),
    ):
        np.testing.assert_array_equal(a, b)
    return motion


def gap_controls(clip, motion, trace, raw_gaps):
    raw, ids = clip.inputs.raw, clip.inputs.player_ids
    gate = (
        raw.mesh_gate_px * restore_type(clip.source, ClipSource).pixel_threshold_scale
    )
    gained = motion.state.mesh_valid & ~raw.mesh_valid
    rows = []
    checked = np.zeros_like(gained)
    max_delta = 0.0
    for gap in raw_gaps:
        p, start, stop = (gap[k] for k in ("player_index", "start", "stop"))
        for frame in np.flatnonzero(gained[p, start:stop]) + start:
            checked[p, frame] = True
            image, inliers = clip.observed_uv_px[p, frame], raw.inlier_views[p, frame]
            if not clip.observed_uv_valid[p, frame][inliers].all():
                raise ValueError(
                    "Frozen reprojection site lost its original observation"
                )
            predicted = turn2_gaps.score(
                turn2_gaps.project(
                    motion.joints_court[p, frame], image, inliers, clip.cameras
                ),
                gate,
            )
            fitted = bool(trace["fit_valid_before_gates"][p, frame])
            control = None
            if fitted:
                joints = trace["fitted_joints_court_m"][p, frame]
                if not np.isfinite(joints).all():
                    raise ValueError("The stage trace fit has invalid joints")
                control = turn2_gaps.score(
                    turn2_gaps.project(joints, image, inliers, clip.cameras), gate
                )
                stored = float(trace["mesh_reprojection_px"][p, frame])
                calculated = control["torso_gate_max_px"]
                # The production placement projects float32 joints and stores
                # the residual in float32. Match that path for trace verification.
                production = turn2_gaps.score(
                    turn2_gaps.project(
                        joints.astype(np.float32), image, inliers, clip.cameras
                    ),
                    gate,
                )
                production_px = production["torso_gate_max_px"]
                np.testing.assert_equal(
                    np.float32(
                        np.finfo(np.float32).max
                        if production_px is None
                        else production_px
                    ),
                    np.float32(stored),
                    err_msg=f"{motion.timeline.clip_id}: player {ids[p]}, frame {frame}",
                )
                if control["passes_gate"] != production["passes_gate"]:
                    raise ValueError("Trace precision changed the mesh gate outcome")
                if calculated is not None:
                    max_delta = max(max_delta, abs(calculated - stored))
            clip_id = motion.timeline.clip_id
            player = int(ids[p])
            rows.append(
                {
                    "clip_id": clip_id,
                    "player": player,
                    "frame": int(frame),
                    "episode": f"{clip_id}:{player}:{start}-{stop}",
                    "start": start,
                    "stop": stop,
                    "gate_px": gate,
                    "replay_reason": None
                    if fitted
                    else turn2_gaps.rejection_name(int(trace["root_reason"][p, frame])),
                    "replay_rejected_by_reprojection": bool(
                        trace["mesh_rejected_by_reprojection"][p, frame]
                    ),
                    "scores": {
                        "filled": predicted,
                        **({"candidate": control} if fitted else {}),
                    },
                }
            )
    np.testing.assert_array_equal(checked, gained)
    return rows, max_delta


def artificial_from_cli(condition):
    groups = condition["artificial"]["groups"]
    targeted = {}
    for label, group in groups.items():
        stored = group["distributions"]
        mesh = group["coverage"]["mesh_available"]
        perf = {
            "mesh_filled": mesh["available"],
            "mesh_target": mesh["target_frames"],
        }
        for key in ("root_error_m", "boundary_velocity_jump_m_s", "coco17_error_m"):
            perf[key] = stored[key]
        perf["heading_error_deg"] = {
            key: value if key == "n" or value is None else float(np.rad2deg(value))
            for key, value in stored["heading_error_rad"].items()
        }
        targeted[label] = perf
    return targeted, widest_future(groups)


def score_clip(directory, report, clip, entry, ref, d0, gaps, jumps, trace, trace_sha):
    inputs, timeline = clip.inputs, clip.inputs.support.timeline
    ids = inputs.player_ids
    theta, mask = ref
    pairs = inputs.support.tracks.continuous_pairs(timeline)
    turns = strong_turns(theta, mask, pairs, timeline.time_s, timeline.fps)
    windows = artificial_windows(clip)
    if not windows:
        raise ValueError(
            "The preregistered synthetic protocol requires an eligible window"
        )
    conditions, headings, residuals, synthetic, jump_details = {}, {}, {}, {}, {}
    base = None
    expected_cases = None
    for name in CONDITIONS:
        published = report["conditions"][name]
        motion = saved_condition(directory, published, clip)
        mesh = motion.state.mesh_valid
        angles = np.where(mesh, physical_heading(motion), np.nan)
        headings[name] = angles
        residuals[name] = fixed_reprojection(clip, motion)
        available = np.isfinite(angles)
        if name == "E0":
            base = body_fields(motion)
            np.testing.assert_array_equal(mesh, inputs.raw.mesh_valid)
        cases = [
            {key: value for key, value in row.items() if key != "mesh_available_frames"}
            for row in published["artificial"]["cases"]
        ]
        if expected_cases is None:
            expected_cases = cases
        if cases != expected_cases or published["artificial"]["windows"] != len(
            windows
        ):
            raise ValueError("Synthetic perturbations differ between configurations")
        targeted, synthetic[name] = artificial_from_cli(published)
        row = {
            "eligible": int(mask.sum()),
            "scored": int((mask & available).sum()),
            "heading_scored_new_missing": int(
                (mask & np.isfinite(headings["E0"]) & ~available).sum()
            ),
            "heading_scored_recovered": int(
                (mask & ~np.isfinite(headings["E0"]) & available).sum()
            ),
            "opposite_cases": opposite_episodes(
                angles, theta, mask, pairs, timeline.fps, ids
            ),
            "turn_events": turn_following(motion, angles, turns),
            "natural": published["natural"],
            "seconds": published["duration_s"]["refinement"],
            "artificial_targeted": targeted,
        }
        jump_details[name] = review_d0_jumps(motion, angles, theta, mask, jumps, d0)
        if name in FILL_METHODS:
            row["natural_gap_audit"] = audit_gaps(motion, d0, gaps)
            row["synthetic_prohibited"] = check_prohibited(
                clip, windows[0], motion.config
            )
            gained = mesh & ~inputs.raw.mesh_valid
            fill = np.logical_or.reduce(
                [
                    getattr(motion.state, field).origin == Origin.interpolated
                    for field in ("root", "heading", "pose")
                ]
            )
            row["gained_without_interpolated_origin"] = int((gained & ~fill).sum())
            if (
                int(gained.sum())
                != published["natural"]["mesh_availability"]["gained_mesh_frames"]
            ):
                raise ValueError("Saved motion and published coverage disagree")
        if name in ("E4", "E5"):
            row["outside_fill"] = changes_outside_fill(motion, base)
            rows, max_delta = gap_controls(clip, motion, trace, gaps)
            row["gap_controls"] = {
                "rows": rows,
                "max_trace_gate_difference_px": max_delta,
            }
        conditions[name] = row
        del motion

    common = mask & np.logical_and.reduce([np.isfinite(h) for h in headings.values()])
    fixed = inputs.raw.inlier_views & clip.observed_uv_valid
    common_2d = np.logical_and.reduce([np.isfinite(r) for r in residuals.values()])
    arrays = {}
    for name, row in conditions.items():
        error = error_deg(headings[name], theta)
        arrays[f"heading_error_{name}_deg"] = error[common]
        row["heading_summary"] = distribution(error[common])
        row["severe_common"] = {
            str(q): count_errors(error, common, pairs, ids, timeline.fps, q)
            for q in (90, 135)
        }
        reproj = reprojection_metrics(residuals[name], common_2d, int(fixed.sum()))
        if reproj != row["natural"]["reprojection"]:
            raise ValueError("Published and readback fixed-point reprojection differ")
        row["reprojection"] = reproj
        row["new_missing_fixed_points"] = int(
            (np.isfinite(residuals["E0"]) & ~np.isfinite(residuals[name])).sum()
        )
    diagnostic = jump_rows(clip, jump_details["E0"], headings, theta, mask)
    for case, extra in zip(
        diagnostic, zip(*jump_details.values(), strict=True), strict=True
    ):
        case["configuration_endpoints"] = {
            name: row["endpoint_errors_deg"]
            for name, row in zip(CONDITIONS, extra, strict=True)
        }
        case["clip_id"] = timeline.clip_id
    combined = {
        "clip_id": timeline.clip_id,
        "fps": timeline.fps,
        "heading_score_mask_rows": int(mask.sum()),
        "common_heading_frames": int(common.sum()),
        "conditions": conditions,
        "synthetic_future": synthetic,
        "windows": len(windows),
        "turns": len(turns),
        "d0_jumps": diagnostic,
        "stage_trace_sha256": trace_sha,
    }
    return combined, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("benchmark", "tracks", "trace", "stores", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        raise ValueError("Use a new dedicated scoring directory")
    receipt = read(ATTEMPT)
    report = read(CLI_OUT / "metrics.json", receipt["cli_metrics_sha256"])
    reference = read(
        REF_OUT / "heading-array-sha256.json",
        receipt["reference_array_manifest_sha256"],
    )
    pinned = read(DRAFT, DRAFT_SHA)
    manifest = read_manifest(args.benchmark.resolve(), MANIFEST)
    ids = manifest["splits"]["test"]
    if (
        report["split"] != "test"
        or reference["split"] != "test"
        or report["clip_ids"] != ids
        or [r["clip_id"] for r in reference["clips"]] != ids
        or [r["clip_id"] for r in report["clips"]] != ids
        or report["code_commit"] != HEAD
        or report["code_sha256"] != SRC_SHA
        or report["validation_record"]["status"] != "matched"
        or report["validation_record"]["sha256"] != DRAFT_SHA
        or report["validation_record"]["adoption_thresholds"]
        != pinned["adoption_thresholds"]
        or any(report[key] != value for key, value in pinned["settings"].items())
    ):
        raise ValueError("The reports do not correspond to the preregistered test")
    sources = read(ROOT / "validation-record-draft-evidence.json")
    for name in ("turn3_validation.py", "turn2_headings.py", "validation_metrics.py"):
        if sources["evaluation_sources_sha256"][name] != sha256(ROOT / name):
            raise ValueError(f"Frozen scoring helper changed: {name}")
    audit = read(AUDIT, AUDIT_SHA)
    diagnose = d0_functions()
    lookup = {
        row["clip_id"]: row for row in manifest["clips"] if row["split"] == "test"
    }
    items = []
    with TemporaryDirectory(prefix=".turn6-score-", dir=ROOT) as tmp:
        stage = Path(tmp) / "scored"
        stage.mkdir()
        for clip_id, cli_entry, ref_entry in zip(
            ids, report["clips"], reference["clips"], strict=True
        ):
            tick = perf_counter()
            entry = lookup[clip_id]
            benchmark = args.benchmark.resolve()
            d = (CLI_OUT / cli_entry["metrics"]).resolve()
            if not d.is_relative_to(CLI_OUT.resolve()):
                raise ValueError("Unexpected location of the published clip metrics")
            cli = read(d)
            if cli["clip_id"] != clip_id:
                raise ValueError("The CLI receipt points to a different clip")
            clip = load_replay(benchmark, entry, args.tracks, HEAD, SRC_SHA)
            ref = frozen_reference(ref_entry, clip)
            d0, gaps, jumps = d0_inputs(diagnose, benchmark, entry, args.stores, clip)
            tag = Path(clip_id).name
            trace, trace_sha = turn2_gaps.read_stage(
                args.trace / tag / "stages.npz",
                entry,
                clip,
                audit["trace_files"][clip_id],
                audit["replay_code_commit"],
                BENCHMARK_SHA,
            )
            if trace_sha != ref_entry["stage_trace_sha256"]:
                raise ValueError(
                    "Frozen reference and rejected candidate use different traces"
                )
            data, angles = score_clip(
                d.parent, cli, clip, entry, ref, d0, gaps, jumps, trace, trace_sha
            )
            del clip, trace
            data["cli_metrics_sha256"] = sha256(d)
            path = stage / f"{tag}.json"
            arrays = stage / f"{tag}.npz"
            write_json_atomic(path, json_value(data))
            np.savez_compressed(arrays, **angles)
            items.append(
                {
                    "clip_id": clip_id,
                    "metrics": path.name,
                    "metrics_sha256": sha256(path),
                    "arrays": arrays.name,
                    "arrays_sha256": sha256(arrays),
                    "elapsed_s": perf_counter() - tick,
                }
            )
            print(
                f"{clip_id}: {data['common_heading_frames']} common heading frames, "
                f"{data['turns']} turns, {items[-1]['elapsed_s']:.1f} s",
                flush=True,
            )
        elapsed = perf_counter() - started
        write_json_atomic(
            stage / "metrics.json",
            {
                "split": "test",
                "code_commit": HEAD,
                "code_sha256": SRC_SHA,
                "evaluation_manifest_sha256": EVAL_SHA,
                "stage_audit_sha256": AUDIT_SHA,
                "cli_metrics_sha256": receipt["cli_metrics_sha256"],
                "reference_arrays_sha256": receipt["reference_array_manifest_sha256"],
                "record_sha256": DRAFT_SHA,
                "script_sha256": sha256(Path(__file__)),
                "d0_sources_sha256": D0_FILES,
                "clips": items,
                "elapsed_s": elapsed,
            },
        )
        stage.rename(out)
    print(
        f"Scored the saved artifacts from {len(items)} clips in {elapsed:.2f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
