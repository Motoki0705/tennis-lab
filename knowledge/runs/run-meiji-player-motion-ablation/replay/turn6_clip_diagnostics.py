"""Tabulate clip-level diagnostics from the archived validation and test runs."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import turn2_gaps
from compare_validation import sha256
from turn2_validation import AUDIT, AUDIT_SHA, read
from turn3_aggregate import formal_turns
from turn3_eval import rules
from turn3_eval.validation_metrics import hash_array
from turn6_run import (
    ATTEMPT,
    CLI_OUT,
    CONDITIONS,
    DRAFT,
    DRAFT_SHA,
    MANIFEST,
    REF_OUT,
    ROOT,
)
from turn6_score import artificial_from_cli
from turn6_summary import write_csv

from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.tennis_scene.player_motion_refinement.v5_replay import (
    COMPONENT_TYPES,
    _Artifact,
    read_manifest,
)
from src.utils.geometry.triangulation import PinholeCamera

BENCHMARK = Path(
    "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5"
).resolve()
TRACE = Path("../parent-2742-issue-2742-primary/outputs/body-placement-study/s0-69")
VALIDATION_E6 = ROOT / "turn3-e6-cli"
VALIDATION_BASELINE = ROOT / "baseline"
SCORED = ROOT / "turn6-test-scored"
C_METHODS = ("E4", "E5", "E6")


def read_raw_fields(entry):
    path = (BENCHMARK / entry["index"]["path"]).resolve()
    index = read(path, entry["index"]["sha256"])
    refs, source = index["artifacts"], index["source"]
    source_sha = entry["source_sha256"]
    if index["source_sha256"] != source_sha:
        raise ValueError("Published camera and mesh sources disagree with the manifest")
    artifacts = {}
    for name in ("body_placement", "multiview_scene_inputs"):
        ref = refs[name]
        if any(ref[k] != v for k, v in entry["components"][name].items()):
            raise ValueError(f"Input pin differs for {name}")
        artifacts[name] = _Artifact(
            path.parent, ref, name, source_sha, COMPONENT_TYPES[name]
        )
    body = artifacts["body_placement"]
    frozen = artifacts["multiview_scene_inputs"]
    cameras = tuple(
        PinholeCamera(
            cam["camera_id"],
            *(frozen.array(cam, k) for k in ("intrinsic", "rotation", "translation")),
        )
        for cam in frozen.payload["alignment"]["geometry"]["cameras"]
    )
    gate = (
        body.document["identity"]["settings"]["reprojection_px"]
        * restore_type(source, ClipSource).pixel_threshold_scale
    )
    return (
        source,
        cameras,
        gate,
        body.array(body.payload["players"], "smpl_valid"),
        body.array(body.payload["players"], "root_valid"),
    )


def e6_gap_metrics(entry, clip_id, expected_frames, trace_sha, path, cli):
    if not expected_frames:
        return {"passed": 0, "valid_root": 0}
    source, cameras, gate, raw_mesh, root_valid = read_raw_fields(entry)
    trace_path = TRACE / Path(clip_id).name / "stages.npz"
    if sha256(trace_path) != trace_sha:
        raise ValueError("Saved placement trace differs from its receipt")
    with np.load(trace_path, allow_pickle=False) as trace:
        np.testing.assert_array_equal(trace["clip_id"], clip_id)
        np.testing.assert_array_equal(trace["saved_mesh_valid"], raw_mesh)
        np.testing.assert_array_equal(
            trace["camera_ids"], [c.camera_id for c in cameras]
        )
        ids = trace["player_ids"]
        image = trace["observations_px"]
        inliers = trace["triangulation_inliers"]
    np.testing.assert_array_equal(cli["player_ids"], ids)
    e6 = cli["conditions"]["E6"]
    clip = SimpleNamespace(source=source, inputs=SimpleNamespace(player_ids=ids))
    joints, valid, _ = turn2_gaps.read_saved_body(path.parent, e6, clip)
    gained = valid & ~raw_mesh
    frames = np.argwhere(gained)
    if {(int(ids[p]), int(f)) for p, f in frames} != expected_frames:
        raise ValueError("Archived E6 recovered different player-frames from E5")
    passed = sum(
        turn2_gaps.score(
            turn2_gaps.project(joints[p, f], image[p, f], inliers[p, f], cameras),
            gate,
        )["passes_gate"]
        for p, f in frames
    )
    return {"passed": passed, "valid_root": int((gained & root_valid).sum())}


def fixed_p95(row):
    return row["reprojection"]["common_points_px"]["p95"]


def clip_rows(split, clip, e6_metrics, val_controls, val_artificial):
    conditions, base = clip["conditions"], clip["conditions"]["E0"]
    turns = formal_turns(clip, "conditions")
    periods = sum(base["natural"]["mesh_availability"]["missing_episodes"].values())
    baseline_lag = rules.quantile(np.asarray(turns["E0"]["lag_s"]) * clip["fps"], 95)
    for name, row in conditions.items():
        mesh = row["natural"]["mesh_availability"]
        gaps = (
            (val_controls if val_controls is not None else row["gap_controls"]["rows"])
            if name in ("E4", "E5")
            else []
        )
        filled_key = name if split == "val" else "filled"
        paired = [g for g in gaps if "candidate" in g["scores"]]
        if name in ("E4", "E5") and len(gaps) != mesh["gained_mesh_frames"]:
            raise ValueError(
                "Natural fill count differs from the saved scoring windows"
            )
        if name == "E6":
            passes = e6_metrics["passed"]
        else:
            passes = sum(g["scores"][filled_key]["passes_gate"] for g in gaps)
        lag = rules.quantile(np.asarray(turns[name]["lag_s"]) * clip["fps"], 95)
        row_artificial = (
            val_artificial[name]
            if name in val_artificial
            else row["artificial_targeted"]
        )
        yield {
            "split": split,
            "clip_id": clip["clip_id"],
            "condition": name,
            "player_frames": mesh["frames"],
            "common_heading_frames": clip["common_heading_frames"],
            "heading_p95_deg": row["heading_summary"]["p95"],
            "heading_p95_delta_deg": row["heading_summary"]["p95"]
            - base["heading_summary"]["p95"],
            "heading_ge_90_frames": row["severe_common"]["90"]["frames"],
            "heading_ge_135_frames": row["severe_common"]["135"]["frames"],
            "fixed_reprojection_p95_px": fixed_p95(row),
            "paired_turns": len(turns[name]["lag_s"]),
            "turn_lag_p95_frames": lag,
            "turn_lag_p95_delta_frames": lag - baseline_lag
            if lag is not None
            else None,
            "mesh_frames": mesh["mesh_frames"],
            "recovered_frames": mesh["gained_mesh_frames"],
            "recovered_episodes": periods - sum(mesh["missing_episodes"].values()),
            "mesh_gate_pass_frames": passes if name in C_METHODS else None,
            "same_frame_rejected_fit_pairs": len(paired)
            if name in ("E4", "E5")
            else None,
            **{
                f"same_frame_median_delta_{key}": rules.quantile(
                    np.asarray(
                        [
                            g["scores"][filled_key][key] - g["scores"]["candidate"][key]
                            for g in paired
                            if g["scores"][filled_key][key] is not None
                            and g["scores"]["candidate"][key] is not None
                        ]
                    ),
                    50,
                )
                for key in ("torso_gate_max_px", "fixed_p95_px")
            },
            "e6_recovered_frames_with_saved_root": e6_metrics["valid_root"]
            if name == "E6"
            else None,
            "longest_missing_s": mesh["longest_missing_seconds"],
            **{
                f"{label}_error_p95_deg": row_artificial[label]["heading_error_deg"][
                    "p95"
                ]
                for label in ("heading_spike/1", "heading_reversal/1")
            },
        }


def main():
    manifest = read_manifest(BENCHMARK, MANIFEST)
    entries = {e["clip_id"]: e for e in manifest["clips"]}
    audit = read(AUDIT, AUDIT_SHA)
    draft = read(DRAFT, DRAFT_SHA)["settings"]["configurations"]
    attempt = read(ATTEMPT)
    refs = read(
        REF_OUT / "heading-array-sha256.json",
        attempt["reference_array_manifest_sha256"],
    )
    for entry in refs["clips"]:
        path = REF_OUT / f"{Path(entry['clip_id']).name}.npz"
        if sha256(path) != entry["npz_sha256"]:
            raise ValueError(
                "Test reference NPZ checksum differs from the frozen receipt"
            )
        with np.load(path, allow_pickle=False) as data:
            for key in ("heading_score_mask", "reference_heading_rad"):
                if hash_array(data[key], entry[key]["dtype"]) != entry[key]:
                    raise ValueError(
                        f"Test reference array differs: {entry['clip_id']} {key}"
                    )

    baseline_clip_reports = {
        row["clip_id"]: row["metrics"]
        for row in read(
            VALIDATION_BASELINE / "metrics.json",
            "b246ec8d67b09fa1ca66245f69ebd0dbf8b92e1e57cd0f3efb646b7bcd8d25c9",
        )["clips"]
    }
    test_scores = {
        row["clip_id"]: row
        for row in read(
            SCORED / "metrics.json",
            "c512e23783ea87690343cd236ed8d0393a46ec2bf41249e89c0435b786271d84",
        )["clips"]
    }
    rows = []
    for split, cli_dir, report_sha in (
        (
            "val",
            VALIDATION_E6,
            "3249ca831da21bdd2180797e6717f389fca57cde34def3b46687a6383e3f62fc",
        ),
        ("test", CLI_OUT, attempt["cli_metrics_sha256"]),
    ):
        report = read(cli_dir / "metrics.json", report_sha)
        ids = manifest["splits"][split]
        if report["split"] != split or [r["clip_id"] for r in report["clips"]] != ids:
            raise ValueError(
                "Archived report clip set differs from the evaluation manifest"
            )
        for cli_row in report["clips"]:
            clip_id = cli_row["clip_id"]
            name = Path(clip_id).name
            metrics_path = cli_dir / cli_row["metrics"]
            cli = read(metrics_path)
            if (
                cli["clip_id"] != clip_id
                or cli["conditions"]["E6"]["config"] != draft["E6"]
            ):
                raise ValueError("Archived E6 uses another input clip or configuration")
            val_controls = None
            val_artificial = {}
            if split == "val":
                clip = read(ROOT / "turn3-formal" / f"{name}.json")
                val_controls = (
                    read(ROOT / "turn2" / f"{name}.json")["gaps"] or {}
                ).get("rows", [])
                baseline = read(VALIDATION_BASELINE / baseline_clip_reports[clip_id])[
                    "conditions"
                ]
                for label in ("heading_spike/1", "heading_reversal/1"):
                    errors = [
                        baseline[method]["artificial"]["groups"][label][
                            "distributions"
                        ]["heading_error_rad"]
                        for method in ("E0", "E4", "E5")
                    ]
                    if any(e != errors[0] for e in errors):
                        raise ValueError(
                            "Validation spike diagnostics depend on the gap mode"
                        )
                val_artificial = {
                    method: artificial_from_cli(source)[0]
                    for method, source in (
                        ("E4", baseline["E4"]),
                        ("E5", baseline["E5"]),
                        ("E6", cli["conditions"]["E6"]),
                    )
                }
            else:
                score = test_scores[clip_id]
                clip = read(SCORED / score["metrics"], score["metrics_sha256"])
            if clip["clip_id"] != clip_id or tuple(clip["conditions"]) != CONDITIONS:
                raise ValueError(
                    "Archived comparison does not cover all frozen configurations"
                )
            e5_rows = (
                val_controls
                if val_controls is not None
                else clip["conditions"]["E5"]["gap_controls"]["rows"]
            )
            if (
                len(e5_rows)
                != clip["conditions"]["E6"]["natural"]["mesh_availability"][
                    "gained_mesh_frames"
                ]
            ):
                raise ValueError("E5 and E6 report different recovered body counts")
            e6_metrics = e6_gap_metrics(
                entries[clip_id],
                clip_id,
                {(g["player"], g["frame"]) for g in e5_rows},
                audit["trace_files"][clip_id]["trace_sha256"],
                metrics_path,
                cli,
            )
            rows.extend(
                clip_rows(split, clip, e6_metrics, val_controls, val_artificial)
            )
    write_csv(ROOT / "turn6-clip-comparison.csv", rows)
    print(
        f"Verified {2 * len(refs['clips'])} test array checksums and exported {len(rows)} clip/configuration rows"
    )


if __name__ == "__main__":
    main()
