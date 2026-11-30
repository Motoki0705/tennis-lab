"""Check the heading contract against the fixed v5 validation split and D0."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from study import BENCHMARK_SHA, dump, git_head, read_json

from src.tennis_scene.evaluation.body_placement.heading import (
    FaceRule,
    HeadingReason,
    heading_difference_rad,
    heading_reference_columns,
    physical_heading_rad,
    player_frame_keys,
)
from src.tennis_scene.evaluation.body_placement.metrics import distribution
from src.tennis_scene.evaluation.body_placement.replay import (
    PlacementClip,
    open_placement_clip,
)
from src.tennis_scene.evaluation.body_placement.stages import (
    face_signed_heading,
    rotation_distance,
    torso_direction,
)
from src.utils.checksum import dual_sha256

REPLAY_HEAD = "3f81fda3a8c7055cfe440226a5e155e47cf00cda"
D0_TABLE_SHA256 = "119b49eeac31061bfc5c98a6ff2d8fb98c0956fb12ab92f6ea407e6d18628e13"
MASK_COMMIT = "08bff9311183555ade7423b68dea5984672f63fe"
DIAGNOSTICS_DIR = Path("knowledge/runs/run-meiji-body-placement-diagnosis")
DIAGNOSTICS_MERGE = "d648f56c911a523e465aa224d767ef00ebb12e95"
TRACE_FIELDS = (
    "player_ids",
    "frame",
    "time_s",
    "body_segment_id",
    "camera_ids",
    "source_view",
    "source_rows",
    "observations_px",
    "observation_visibility",
    "observation_confidence",
    "measured_joints_court_m",
    "measured_joints_valid",
    "triangulation_inliers",
    "triangulation_reprojection_px",
    "frame_ambiguous",
    "id_ambiguous",
    "observed_pelvis_xy",
    "observed_chest_xy",
    "observed_lr_consistent",
    "geometry_heading_xy",
    "geometry_heading_valid",
    "geometry_heading_agrees_with_labels",
    "final_root_body_to_court",
    "root_valid",
    "exported_root_body_to_court",
    "export_mesh_valid",
)
D0_FIELDS = (
    "clip_id",
    "frame",
    "clip_t_s",
    "player_id",
    "body_segment",
    "axis_valid",
    "reference_rad",
    "reference_strong",
    "forward_rad",
    "source_rows",
)


def load_trace(
    path: Path, clip: PlacementClip, scene_sha: str, *, expected_sha256: str
) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{clip.source.clip_id}: fixed S0 trace checksum mismatch for {path} "
            f"(expected {expected_sha256}, found {actual_sha256})"
        )
    # Decode the same bytes that passed the checksum gate.
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        expected = {
            "schema_version": 1,
            "clip_id": clip.source.clip_id,
            "fps": clip.source.fps,
            "benchmark_manifest_sha256": BENCHMARK_SHA,
            "scene_index_sha256": scene_sha,
            "replay_code_commit": REPLAY_HEAD,
        }
        for key, value in expected.items():
            if archive[key].item() != value:
                raise ValueError(f"Unexpected {key} in {path}")
        trace = {key: archive[key] for key in TRACE_FIELDS}
    people = clip.people
    grouped, skeleton = people.grouped, people.skeleton
    expected_arrays = {
        "player_ids": grouped.identities,
        "frame": np.arange(clip.source.num_frames),
        "time_s": np.arange(clip.source.num_frames) / clip.source.fps,
        "camera_ids": np.asarray(clip.source.camera_ids),
        "source_rows": people.source_rows.swapaxes(1, 2),
        "observations_px": grouped.uv_px.swapaxes(1, 2),
        "observation_visibility": grouped.visibility.swapaxes(1, 2),
        "observation_confidence": grouped.confidence.swapaxes(1, 2),
        "triangulation_inliers": skeleton.inliers.swapaxes(1, 2),
        "triangulation_reprojection_px": skeleton.reprojection_px.swapaxes(1, 2),
        "measured_joints_valid": skeleton.valid,
        "measured_joints_court_m": np.where(
            skeleton.valid[..., None], skeleton.positions, np.nan
        ),
        "frame_ambiguous": people.frame_ambiguous,
        "id_ambiguous": people.id_ambiguous,
    }
    for key, value in expected_arrays.items():
        np.testing.assert_array_equal(
            trace[key], value, err_msg=f"{clip.source.clip_id}: {key}"
        )
    torso = torso_direction(skeleton.positions, skeleton.valid)
    legacy, valid = face_signed_heading(skeleton.positions, skeleton.valid, torso)
    for key, value in {
        "observed_pelvis_xy": torso.pelvis_xy,
        "observed_chest_xy": torso.chest_xy,
        "observed_lr_consistent": torso.labels_consistent,
        "geometry_heading_xy": legacy,
        "geometry_heading_valid": valid,
        "geometry_heading_agrees_with_labels": valid
        & ((legacy * torso.chest_xy).sum(-1) > 0),
    }.items():
        np.testing.assert_array_equal(
            trace[key], value, err_msg=f"{clip.source.clip_id}: {key}"
        )
    return trace


def join_d0(
    historical: dict[str, np.ndarray], ident: str, trace: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    keys = player_frame_keys(trace)
    rows = np.flatnonzero(historical["clip_id"] == ident)
    old_keys = np.empty(rows.shape, dtype=keys.dtype)
    for key, source in zip(
        keys.dtype.names,
        ("frame", "clip_t_s", "player_id", "body_segment"),
        strict=True,
    ):
        old_keys[key] = historical[source][rows]
    order = np.argsort(old_keys)
    np.testing.assert_array_equal(old_keys[order], np.sort(keys.ravel()))
    matched = rows[order[np.searchsorted(old_keys, keys, sorter=order)]]
    np.testing.assert_array_equal(
        historical["source_rows"][matched], trace["source_rows"]
    )
    return {
        name: historical[name][matched]
        for name in ("reference_rad", "reference_strong", "axis_valid", "forward_rad")
    }


def abs_delta_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(np.rad2deg(heading_difference_rad(a, b)))


def summarize(columns: dict[str, np.ndarray], final: dict[str, np.ndarray]) -> dict:
    heading = columns["reference_heading_rad"]
    cohorts = {
        "signed": np.isfinite(heading),
        "strong": columns["reference_heading_strong"],
        "score_mask": columns["heading_score_mask"],
    }
    return {
        "player_frames": heading.size,
        "axis": int(columns["reference_torso_axis_valid"].sum()),
        **{name: int(mask.sum()) for name, mask in cohorts.items()},
        "reasons": {
            prefix: {
                reason.name: int((columns[f"{prefix}_heading_reason"] == reason).sum())
                for reason in HeadingReason
            }
            for prefix in ("reference", "reference_hip", "reference_shoulder")
        },
        "valid_by_support_view_count": np.bincount(
            columns["reference_heading_support_views"][cohorts["signed"]], minlength=5
        ).tolist(),
        "swap_tested_camera_pairs": int(columns["reference_lr_swap_tested"].sum()),
        "swap_suspect_camera_pairs": int(columns["reference_lr_swap_suspect"].sum()),
        "swap_suspected_player_frames": int(
            columns["reference_lr_swap_suspected"].sum()
        ),
        "heading_difference_deg": {
            name: {
                cohort: distribution(abs_delta_deg(values[common], heading[common]))
                for cohort, mask in cohorts.items()
                for common in (mask & np.isfinite(values),)
            }
            for name, values in final.items()
        },
    }


def mask_parity(new: np.ndarray, old: np.ndarray) -> dict[str, int]:
    return {
        "common": int((new & old).sum()),
        "new_only": int((new & ~old).sum()),
        "old_only": int((~new & old).sum()),
    }


def angle_parity(new: np.ndarray, old: np.ndarray) -> dict:
    new_valid, old_valid = np.isfinite(new), np.isfinite(old)
    shared = new_valid & old_valid
    delta = abs_delta_deg(new[shared], old[shared])
    return {
        **mask_parity(new_valid, old_valid),
        "difference_deg": distribution(delta),
        "difference_over_0_001_deg": int((delta > 0.001).sum()),
        "difference_at_least_135_deg": int((delta >= 135).sum()),
    }


def pool_clips(clips: tuple[dict[str, np.ndarray], ...]) -> dict[str, np.ndarray]:
    return {
        key: np.concatenate([clip[key].ravel() for clip in clips]) for key in clips[0]
    }


def main() -> None:
    from render_heading_window import CLIP_ID, ENDPOINTS, PLAYER_ID, render_window

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("pin", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("d0_table", type=Path)
    parser.add_argument("body_models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    start = perf_counter()
    manifest = read_json(args.benchmark / "manifest.json", BENCHMARK_SHA)
    ids = manifest["splits"]["val"]["clip_ids"]
    pin = read_json(args.pin)
    if (
        len(set(ids)) != len(ids)
        or len(ids) != 11
        or pin["benchmark_manifest_sha256"] != BENCHMARK_SHA
    ):
        raise ValueError("Expected the complete pinned v5 validation split")
    audit_path = DIAGNOSTICS_DIR / "s0-audit.json"
    audit = read_json(audit_path)
    if audit["schema_version"] != 1 or audit["replay_code_commit"] != REPLAY_HEAD:
        raise ValueError(f"Expected the audit for the fixed S0 replay in {audit_path}")
    expected_trace_digests = {
        ident: audit["trace_files"][ident]["trace_sha256"] for ident in ids
    }
    if dual_sha256(args.d0_table) != D0_TABLE_SHA256:
        raise ValueError("Historical D0 table checksum differs")
    with np.load(args.d0_table, allow_pickle=False) as archive:
        historical = {key: archive[key] for key in D0_FIELDS}

    validations = []
    per_clip: dict[str, dict] = {}
    legacy_opposite = []
    for ident in ids:
        record = pin["clips"][ident]
        clip = open_placement_clip(
            args.benchmark / record["scene"]["path"],
            scene_sha256=record["scene"]["sha256"],
        )
        path = args.traces / Path(ident).name / "stages.npz"
        trace_digest = expected_trace_digests[ident]
        trace = load_trace(
            path, clip, record["scene"]["sha256"], expected_sha256=trace_digest
        )
        primary = heading_reference_columns(trace, clip.cameras)
        d0 = heading_reference_columns(
            trace, clip.cameras, face_rule=FaceRule.NOSE_EARS_OR_EYES
        )
        old = join_d0(historical, ident, trace)
        final = {
            "replay_r_final": physical_heading_rad(
                trace["final_root_body_to_court"], trace["root_valid"]
            ),
            "published_v5_mesh": physical_heading_rad(
                trace["exported_root_body_to_court"], trace["export_mesh_valid"]
            ),
        }
        legacy = np.arctan2(
            trace["geometry_heading_xy"][..., 1], trace["geometry_heading_xy"][..., 0]
        )
        for p, t in np.argwhere(abs_delta_deg(legacy, old["reference_rad"]) >= 135):
            legacy_opposite.append(
                {
                    "clip_id": ident,
                    "raw_player_id": int(trace["player_ids"][p]),
                    "frame": int(trace["frame"][t]),
                    "v1_deg": float(np.rad2deg(legacy[p, t])),
                    "d0_deg": float(np.rad2deg(old["reference_rad"][p, t])),
                    "d0_face_coco17": d0["reference_heading_face_keypoints"][
                        p, t
                    ].tolist(),
                    "primary_reason": HeadingReason(
                        int(primary["reference_heading_reason"][p, t])
                    ).name,
                }
            )
        per_clip[ident] = {
            "trace_sha256": trace_digest,
            "scene_sha256": record["scene"]["sha256"],
            "nose_ears": summarize(primary, final),
            "d0": summarize(d0, final),
        }
        clip_dir = args.output / Path(ident).name
        clip_dir.mkdir()
        headings = clip_dir / "heading-reference.npz"
        np.savez_compressed(
            headings,
            **primary,
            **{
                f"d0_{key}": value
                for key, value in d0.items()
                if key.startswith(("reference_heading", "heading_score_mask"))
            },
            **{
                key: trace[key]
                for key in (
                    "frame",
                    "time_s",
                    "player_ids",
                    "body_segment_id",
                    "final_root_body_to_court",
                    "root_valid",
                    "camera_ids",
                )
            },
            final_heading_rad=final["replay_r_final"],
            published_v5_heading_rad=final["published_v5_mesh"],
            clip_id=np.asarray(ident),
            source_trace_sha256=np.asarray(per_clip[ident]["trace_sha256"]),
            benchmark_manifest_sha256=np.asarray(BENCHMARK_SHA),
        )
        per_clip[ident]["heading_archive_sha256"] = dual_sha256(headings)
        if ident == CLIP_ID:
            (player,) = np.flatnonzero(trace["player_ids"] == PLAYER_ID)
            start_f, end_f = ENDPOINTS
            rotations = trace["exported_root_body_to_court"][player]
            display = {
                **trace,
                **primary,
                **final,
                "d0_heading": d0["reference_heading_rad"],
            }
            window = render_window(
                args.benchmark,
                record,
                clip,
                display,
                player,
                args.body_models,
                clip_dir,
            )
            window["from_frame"], window["to_frame"] = start_f, end_f
            window["published_heading_step_deg"] = float(
                abs_delta_deg(
                    final["published_v5_mesh"][player, end_f],
                    final["published_v5_mesh"][player, start_f],
                )
            )
            window["replay_heading_step_deg"] = float(
                abs_delta_deg(
                    final["replay_r_final"][player, end_f],
                    final["replay_r_final"][player, start_f],
                )
            )
            window["published_so3_step_deg"] = float(
                np.rad2deg(
                    rotation_distance(
                        rotations[end_f : end_f + 1], rotations[start_f : start_f + 1]
                    )[0]
                )
            )
            dump(args.output / "clip-012-evidence.json", window)
        validations.append((primary, d0, old, final, {"heading": legacy}))
        print(
            f"{ident}: {primary['heading_score_mask'].sum()} scoring rows", flush=True
        )

    primary, d0, old, final, legacy_columns = map(
        pool_clips, zip(*validations, strict=True)
    )
    legacy = legacy_columns["heading"]
    if len(legacy) != len(historical["clip_id"]) or len(legacy) != 36380:
        raise ValueError(
            "Validation trace and D0 table must cover the same 36,380 rows"
        )
    summary = {
        "code_commit": git_head(),
        "mask_commit": MASK_COMMIT,
        "replay_code_commit": REPLAY_HEAD,
        "diagnostics_bundle": {
            "path": DIAGNOSTICS_DIR.as_posix(),
            "merge_commit": DIAGNOSTICS_MERGE,
            "files_sha256": {
                name: dual_sha256(DIAGNOSTICS_DIR / name)
                for name in (
                    "study.py",
                    "diagnose.py",
                    "render_diagnostics.py",
                    "split.json",
                    "s0-audit.json",
                )
            },
        },
        "benchmark_manifest_sha256": BENCHMARK_SHA,
        "benchmark_sha256sums_sha256": pin["sha256sums_sha256"],
        "verified_release_files": pin["verified_benchmark_files"],
        "v1_manifest_sha256": pin["v1_manifest_sha256"],
        "v1_v5_equal_person_component_clips": pin["v1_v5_equal_person_component_clips"],
        "v1_v5_relinked_component_clips": pin["v1_v5_relinked_component_clips"],
        "d0_table_sha256": D0_TABLE_SHA256,
        "validation_clips": ids,
        "nose_ears": summarize(primary, final),
        "d0": summarize(d0, final),
        "primary_vs_d0": angle_parity(
            primary["reference_heading_rad"], d0["reference_heading_rad"]
        ),
        "v1_vs_historical_d0": angle_parity(legacy, old["reference_rad"]),
        "v1_vs_historical_d0_differences_at_least_135_deg": legacy_opposite,
        "v1_geometry_identical": True,
        "d0_vs_historical_axis": mask_parity(
            d0["reference_torso_axis_valid"], old["axis_valid"]
        ),
        "d0_vs_historical_strong": mask_parity(
            d0["reference_heading_strong"], old["reference_strong"]
        ),
        "d0_vs_historical_angles": angle_parity(
            d0["reference_heading_rad"], old["reference_rad"]
        ),
        "published_heading_vs_historical": angle_parity(
            final["published_v5_mesh"], old["forward_rad"]
        ),
        "per_clip": per_clip,
        "analysis_and_render_wall_s": perf_counter() - start,
    }
    dump(args.output / "validation.json", summary)
    print(f"Validation and diagnostic video complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
