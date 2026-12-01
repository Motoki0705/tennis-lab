"""Join the pinned #2874 observation-only headings to validation replay rows."""

import importlib.util
import sys
from hashlib import sha256 as hash_bytes

import numpy as np

from compare_validation import sha256
from validation_metrics import error_deg

REFERENCE_HEAD = "84f671cdb7655c4dc895bd57c301296905057004"
MASK_CONTRACT_HEAD = "08bff9311183555ade7423b68dea5984672f63fe"
REFERENCE_MODULE_SHA = (
    "f115770428af65998dce0eb47bcc3d0ac626eed4ca1b61706acc8c7021f0d678"
)
REFERENCE_README_SHA = (
    "f955f285d09af4398348dd5d0a2602f7fc8a6ee0ba42ef29f4075b333570bb3c"
)
TRACE_FIELDS = (
    "camera_ids",
    "player_ids",
    "frame",
    "time_s",
    "body_segment_id",
    "measured_joints_court_m",
    "measured_joints_valid",
    "triangulation_inliers",
    "triangulation_reprojection_px",
    "observations_px",
    "observation_visibility",
    "observation_confidence",
    "frame_ambiguous",
    "id_ambiguous",
)
ARRAY_HASH_DEFINITION = {
    "hash": "SHA-256 over headerless C-contiguous bytes",
    "axes": [
        "raw_player_id in frozen archive order",
        "original clip frame in ascending order",
    ],
    "mask_dtype": "|b1 (one byte, false=0 and true=1)",
    "angle_dtype": "<f8 (little-endian IEEE 754 float64 radians)",
    "nan_payload": "0x7ff8000000000000",
}


def reference_module(directory):
    directory = directory / "src/tennis_scene/evaluation/body_placement"
    path = directory / "heading.py"
    if (
        sha256(path) != REFERENCE_MODULE_SHA
        or sha256(directory / "README.md") != REFERENCE_README_SHA
    ):
        raise ValueError("#2874 reference checkout differs from the approved HEAD")
    spec = importlib.util.spec_from_file_location("_i2855_pinned_2874_reference", path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import the pinned #2874 module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def hash_array(array, dtype):
    canonical = np.array(array, dtype=dtype, order="C", copy=True)
    if dtype == "<f8":
        canonical.view("<u8")[np.isnan(canonical)] = 0x7FF8000000000000
    return {
        "shape": list(canonical.shape),
        "dtype": canonical.dtype.str,
        "sha256": hash_bytes(canonical.tobytes()).hexdigest(),
    }


def heading_reference(clip, entry, trace_path, receipt, audit, module):
    inputs = clip.inputs
    raw, timeline, tracks = inputs.raw, inputs.support.timeline, inputs.support.tracks
    digest = sha256(trace_path)
    if digest != receipt["trace_sha256"]:
        raise ValueError("Mismatch with the audited v5 replay trace")
    with np.load(trace_path, allow_pickle=False) as npz:
        for key, expected in (
            ("schema_version", 1),
            ("clip_id", timeline.clip_id),
            ("fps", timeline.fps),
            ("scene_index_sha256", entry["index"]["sha256"]),
            ("benchmark_manifest_sha256", inputs.provenance.benchmark_manifest_sha256),
            ("replay_code_commit", audit["replay_code_commit"]),
            ("saved_mesh_valid", raw.mesh_valid),
        ):
            np.testing.assert_array_equal(npz[key], expected, err_msg=key)
        trace = {key: npz[key] for key in TRACE_FIELDS}
    keys = module.player_frame_keys(trace)
    np.testing.assert_array_equal(
        keys,
        module.player_frame_keys(
            {
                "player_ids": inputs.player_ids,
                "frame": timeline.frames,
                "time_s": timeline.time_s,
                "body_segment_id": tracks.body_segment,
            }
        ),
    )
    np.testing.assert_array_equal(trace["camera_ids"], timeline.camera_ids)
    for actual, expected in (
        (trace["measured_joints_valid"], raw.observed_coco17_valid),
        (
            trace["measured_joints_court_m"][raw.observed_coco17_valid],
            raw.observed_coco17[raw.observed_coco17_valid],
        ),
        (trace["triangulation_inliers"], raw.inlier_views),
        (
            trace["triangulation_reprojection_px"][raw.inlier_views],
            raw.reprojection_px[raw.inlier_views],
        ),
        (trace["observation_visibility"], clip.observed_uv_valid),
        (
            trace["observation_confidence"][clip.observed_uv_valid],
            raw.confidence[clip.observed_uv_valid],
        ),
        (
            trace["observations_px"][clip.observed_uv_valid],
            clip.observed_uv_px[clip.observed_uv_valid],
        ),
    ):
        np.testing.assert_array_equal(
            actual, expected, err_msg="Live v5 input and observation trace disagree"
        )
    columns = module.heading_reference_columns(
        trace, clip.cameras, face_rule=module.FaceRule.NOSE_EARS
    )
    strong, angle, mask = (
        columns[k]
        for k in (
            "reference_heading_strong",
            "reference_heading_rad",
            "heading_score_mask",
        )
    )
    np.testing.assert_array_equal(
        mask, strong & ~columns["reference_lr_swap_suspected"]
    )
    if not np.isfinite(angle[mask]).all():
        raise ValueError("Nonfinite reference heading on an eligible row")
    audit_rows = {
        "clip_id": timeline.clip_id,
        "raw_player_ids": inputs.player_ids.tolist(),
        "frames": [int(timeline.frames[0]), int(timeline.frames[-1])],
        "stage_trace_sha256": digest,
        "heading_score_mask": hash_array(mask, "|b1"),
        "reference_heading_rad": hash_array(angle, "<f8"),
        "reasons": {
            part: {
                name.name: int((columns[f"{part}_heading_reason"] == name).sum())
                for name in module.HeadingReason
            }
            for part in ("reference", "reference_hip", "reference_shoulder")
        },
        "strong": int(strong.sum()),
        "score_mask": int(mask.sum()),
        "suspected_swap_rows": int(columns["reference_lr_swap_suspected"].sum()),
        "strong_excluded_swap_rows": int((strong & ~mask).sum()),
        "tested_pairs": columns["reference_lr_swap_tested"]
        .sum(axis=(0, 1, 2))
        .tolist(),
        "suspect_pairs": columns["reference_lr_swap_suspect"]
        .sum(axis=(0, 1, 2))
        .tolist(),
    }
    return columns, audit_rows


def strata(columns, heading, common):
    def summarize(values):
        values = values[np.isfinite(values)]
        median, p95 = (
            map(float, np.percentile(values, [50, 95])) if len(values) else (None, None)
        )
        return {"n": len(values), "median_deg": median, "p95_deg": p95}

    error = error_deg(heading, columns["reference_heading_rad"])
    support = columns["reference_heading_support_views"]
    confidence = columns["reference_heading_face_confidence"].min(axis=-1)
    return {
        "hip": summarize(
            error_deg(heading[common], columns["reference_hip_heading_rad"][common])
        ),
        "shoulder": summarize(
            error_deg(
                heading[common], columns["reference_shoulder_heading_rad"][common]
            )
        ),
        "supported_views": {
            str(i): summarize(error[common & (support == i)]) for i in (2, 3, 4)
        },
        "face_confidence_0_50_to_0_75": summarize(error[common & (confidence < 0.75)]),
        "face_confidence_0_75_up": summarize(error[common & (confidence >= 0.75)]),
    }
