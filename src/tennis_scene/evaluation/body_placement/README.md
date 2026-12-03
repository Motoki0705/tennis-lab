# Four-camera body placement replay

`open_placement_clip(index, scene_sha256=...)` reads a frozen multiview 3D-tracking
scene index and its adopted inputs. It checks the source, all required dependency
ports and their adopted references against the multiview recipe. It also matches
cached GVHMR poses to the selected camera, player ID and sampled frames.
The index, media and component artifacts remain read-only. Bind relocated media
to the recorded camera hashes before drawing overlays. Geometry assets must
match the checksums from the saved placement.

`replay_placement(clip, body, config=clip.config(overrides))` calls the production
placement core. `cpu_geometry(clip, asset_paths)` borrows only the SMPL geometry
models. The recorded 1080p configuration is resolved at the original image size
and native FPS. Every archived v5 field must be present, including fields supplied
as overrides. Each constructor field of the checked-out solver must be covered
by the saved settings or an explicit override. A new solver field absent from the
archive therefore requires an explicit comparison value. Unknown fields in the
archive or overrides raise an error.
`placement_parity` compares the saved masks, reason codes and common valid root
positions. These are floating-point CPU replays of placements whose saved meshes
were generated on CUDA.

## Meiji multiview-v6 evaluation

Use the 11 validation clips in the published v6 directory, the pinned D0
evaluation manifest and the neutral SMPL assets. Set `main_checkout` to the
absolute path of a current `main` checkout and `evaluation_checkout` to a
checkout of `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`. Both checkouts need the
project Python environment. The released v6 settings predate the eight G90F45
fields, so the current checkout requires all eight in `--placement-overrides`.

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
module=src.tennis_scene.evaluation.body_placement
benchmark=$(realpath "$main_checkout/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6")
manifest="$evaluation_checkout/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json"
models="$main_checkout/ckpt/body_models"
mkdir -p "$main_checkout/outputs"
out=$(mktemp -d "$main_checkout/outputs/v6-placement.XXXXXX")
common=(--split val --benchmark "$benchmark" --evaluation-manifest "$manifest")

cat > "$out/g90f45.json" <<'JSON'
{
  "exclude_single_outlier_view": true,
  "outlier_view_heading_window_frames": 8,
  "outlier_view_heading_max_deg": 45,
  "gvhmr_boundary_hold": "fixed_endpoint",
  "gvhmr_flip_refit_seed_deg": 90,
  "gvhmr_flip_refit_grow_deg": 90,
  "gvhmr_flip_refit_max_deg": 45,
  "gvhmr_flip_refit_sigma_deg": 10
}
JSON

(
  cd "$evaluation_checkout"
  env -u PYTHONPATH .venv/bin/python -m "$module" reference "${common[@]}" --output "$out/reference"
  env -u PYTHONPATH .venv/bin/python -m "$module" replay "${common[@]}" --body-models "$models" \
    --output "$out/baseline"
)

(
  cd "$main_checkout"
  env -u PYTHONPATH .venv/bin/python -m "$module" replay "${common[@]}" --body-models "$models" \
    --placement-overrides "$out/g90f45.json" --output "$out/candidate"
)

(
  cd "$evaluation_checkout"
  env -u PYTHONPATH .venv/bin/python -m "$module" score "${common[@]}" --reference "$out/reference" \
    --baseline "$out/baseline" --candidate "$out/candidate" --output "$out/report.json"
)
```

`replay` uses the checked-out placement and scene assembly with the released
T2-backed observations, selected views and GVHMR parameters. It restores the
released solver settings. For a validation candidate, pass explicit solver
changes as a JSON object via `--placement-overrides`. Use a new directory for
each bundle. Receipts record the source commit, solver overrides, input hashes
and file checksums. The reference bundle records canonical SHA-256 hashes of
`reference_heading_rad` and `heading_score_mask` in raw player and native frame order. Scoring
checks the raw player ID, frame, time and frozen body segment keys. Turn
windows also require the frozen identity and track continuity.
Validation generation and scoring check the heading arrays and turn continuity
against the [published validation hashes](validation_reference_sha256.json).

The scoring baseline requires a clean replay with an empty override map. The
evaluation checkout above predates the eight fields and produces that baseline
from the released settings. For an NPZ SHA-256 comparison on current `main`, make
a separate replay with `exclude_single_outlier_view` and `gvhmr_boundary_hold`
set to `false` and the other six fields set to `null`. Use that bundle for the
hash comparison and the empty-override bundle for `score`.

`score` checks the input hashes and the replay against the checksum-pinned
public SceneResult before scoring. The root, heading and mesh validity masks, root
rejection codes and availability of physical heading must match exactly. The
maximum root position difference is limited to 1 mm and the maximum circular
difference in both scene yaw and physical heading to 0.25°. The validation
maxima of 0.0772 mm for root position and 0.07360° for physical heading are
within these tolerances. Comparing CPU replays through the same path keeps the
paired differences exactly zero when the implementation is unchanged.

The JSON report includes per-clip values, both replay commits, baseline mask
and root position differences against the released SceneResult, and the
candidate-minus-baseline differences and 95% intervals from 10,000 paired clip
resamples (seed 2855). Mesh coverage pools player-frames and disappearance
counts contiguous missing runs per player. Heading statistics use the common
scoring cohort. The report gives frame-pooled heading quantiles and uses paired
within-clip quantiles for decisions. Fixed-point P95 uses common inlier
observations. Turn amplitude P10 pools common turn windows. At least one
primary metric must improve with its interval clear of zero, and all primary
and secondary metrics must stay within their noninferiority margins.

### Final test preregistration

Commit `knowledge/research/meiji-player-gap-heading/state.md` with a single
`json` fenced block under `## 最終testの事前登録`. Give the full candidate
commit and the effective solver overrides. Use `{}` for the released settings.
Record the score command as Python arguments with absolute input and output paths.

```json
{
  "experiment_id": "example-candidate",
  "commit": "0123456789abcdef0123456789abcdef01234567",
  "placement_overrides": {"temporal_weight": 0.05},
  "decision_rule": "meiji_player_gap_heading_v1",
  "evaluation_command": [
    "-m", "src.tennis_scene.evaluation.body_placement", "score",
    "--split", "test", "--benchmark", "/data/multiview-v6",
    "--reference", "/work/final/reference", "--baseline", "/work/final/baseline",
    "--candidate", "/work/final/candidate", "--output", "/work/final/report.json"
  ]
}
```

Each test invocation supplies `--split test`, `--preregistration-commit` with
the full commit containing that `state.md`, and `--preregistration-path
knowledge/research/meiji-player-gap-heading/state.md`. Append the two Git
locators when invoking the recorded score command, once the state commit is
known. The evaluator reads the file from that commit and records its SHA-256.
Reference and replay write to the paths registered in `evaluation_command`.
Candidate replay uses a clean checkout of the registered candidate commit and
takes its overrides from the committed JSON. The baseline uses the released
settings. Scoring checks all three receipts against the same registration.

## Player-frame trace v1

Pass a `StageRecorder` as `trace_sink` and call `finish(placed)` to receive the
columns below. The sink receives a read-only snapshot of each public trace.
The exported masks and reason codes have their own arrays. Array axes start with
`(P, T)` in the exact `player_ids` order and
native zero-based `frame` order, except for the separate axes in the first row.
Per-view columns use `(P, T, V, ...)` in `camera_ids` order. Joint axes use COCO17.
Position units are metres in the original aligned court coordinate system with
vertical +Z. Rotations multiply column vectors on the left.

| Columns | Units and validity |
| --- | --- |
| `player_ids`, `frame`, `time_s`, `camera_ids`, `source_view` | Separate axes `(P)`, `(T)`, `(T)`, `(V)`, `(P)`. Source view indexes `camera_ids`. Time is clip-relative frame / native FPS. |
| `source_rows`, `observations_px`, `observation_visibility`, `observation_confidence`, `triangulation_inliers`, `triangulation_reprojection_px` | Original detector row IDs, native pixels, observation and triangulation support masks, score and inlier residual. Row ID −1 is absent. Gate pixels and scores by visibility and triangulation residuals by inlier masks. |
| `measured_joints_court_m`, `measured_joints_valid`, `joint_weights`, `sufficient_joints` | Measured 3D joints with NaN for unavailable coordinates. Positive weights identify joints that can contribute to placement. Enough weights alone do not imply a recovered body or an observable yaw. |
| `id_observed`, `representative_observed`, `frame_ambiguous`, `id_ambiguous` | Original selected track row in any view, original row in the source view, and the two fixed tracking flags. |
| `body_segment_id`, `body_input_available`, `body_segment_boundary`, `fit_interval_boundary` | Person-local GVHMR segment index, with −1 outside all segments. Boundaries mark the first frame after a segment change or fit availability change. Frame 0 is marked when covered. |
| `observed_pelvis_xy`, `observed_chest_xy`, `observed_lr_consistent` | In the court XY plane, the unit forward normals induced by the anatomical right-minus-left hip/shoulder axes. Missing joints and horizontal widths below 8 cm yield NaN. Agreement requires the signed normals within 60 degrees. |
| `geometry_heading_xy`, `geometry_heading_valid`, `geometry_heading_agrees_with_labels` | Face-signed observed torso unit normal. Requires the measured nose and both ears, consistent torso axes, at least 3 cm in the normal direction, and nose offset within 60 degrees of either normal. The label agreement indicates the sign picked by the torso labels alone. This reference uses measured geometry and can be wrong. |
| `source_root_body_to_court`, `source_local_body_pose_rad`, `source_local_pose_max_step_rad` | GVHMR incam orientation composed with camera-to-court. Dense segment-local SO(3) interpolation. Local body pose is `(P,T,21,3)` parent-relative axis-angle in radians. Its maximum principal step is in radians within segments. |
| `source_mesh_pelvis_xy`, `source_mesh_chest_xy`, `fitted_mesh_pelvis_xy`, `fitted_mesh_chest_xy` | Same physical direction definition applied to mesh-regressed COCO17 before and after the yaw correction. Source mesh needs enough measured joints to run the geometry reconstruction. The fitted mesh directions can be present on rows later rejected by the gates. |
| `initial_yaw_correction_rad`, `initial_hip_position_court_m` | Framewise scaled Procrustes initialization on supported rows. Initial yaw uses principal angles. |
| `yaw_correction_rad`, `hip_position_court_m`, `fitted_joints_court_m`, `final_root_body_to_court`, `fit_valid_before_gates` | Fitted yaw (possibly unwrapped), hip centre, placed mesh-regressed COCO17 and physical body-to-court rotation. The v1 trace composes the yaw-only correction with the source rotation. A speed-rejected fit remains available here for diagnosis. |
| `root_position_court_m`, `published_yaw_rad`, `root_valid`, `heading_valid`, `mesh_valid`, `root_reason`, `mesh_reprojection_px`, `mesh_rejected_by_reprojection` | Gated SMPL joint0 position, yaw and three validity masks. Root code 1 means no body, 6 is the 12 m/s gate, and 101–105 follow `PlacementRejection`. Mesh residual is the gate's maximum torso pixel residual. |
| `boundary_hold_root_valid`, `final_rotation_valid` | The first mask identifies roots made valid by holds outside the saved segments. The second identifies valid final rotations after the root gate, using the fitted rotation inside saved segments and the rendered rotation on held frames with a valid mesh. |
| `renderer_root_body_to_court`, `renderer_contract_delta_rad` | Rotation decoded on mesh-valid rows using the renderer composition. The delta compares this to the independent fitted rotation on saved fit rows, in radians. |
| `{source,fit,final}_step_rad`, `{source,fit,final}_angular_velocity_court_rad_s`, `{source,fit,final}_angular_acceleration_court_rad_s2` | SO(3) principal angle and spatial rotvec derivatives. Velocity at `t` uses `(t-1,t)`. Acceleration at `t` uses `(t-1,t,t+1)`. The suffixes `_z_rad_s[2]` and `_horizontal_rad_s[2]` give the signed court Z component and the XY norm. Source derivatives use body support, fit derivatives use pre-gate fit support, and final derivatives use `final_rotation_valid`. |

Unavailable float diagnostics use NaN. A held frame with a valid root and a
rejected mesh has `boundary_hold_root_valid` set and no encoded rotation, so
its final rotation and heading are unavailable. Held frames keep segment ID −1
and have no source or fit stage record. Rotation derivatives require adjacent
valid samples in one saved segment. The renderer uses `Rz(published_yaw) @ A @
R(encoded).T`, with `A` the SMPL Y-up to court Z-up conversion. For saved v5
E0 outputs, the study adds `saved_*_valid`, `saved_root_reason`,
`saved_root_position_court_m`, `export_mesh_valid`, `exported_root_body_to_court`,
`export_step_rad` and `export_contract_delta_rad`. Use the saved masks with the
v5 baseline and the exported rotation where `export_mesh_valid` is true.
The replay rotation and correction have their own masks. Each archive records its
format version, clip ID, FPS, benchmark manifest hash, scene hash and replay commit.

## Face-signed heading reference

`StageRecorder.finish` adds the columns below. `heading_reference_columns` in
[`heading.py`](heading.py) derives the same reference columns from v1 archives
and their aligned cameras. The v1 geometry columns remain available for replay
parity. For new evaluations use `reference_heading_rad` and `heading_score_mask`.

Heading is the azimuth of the physical front on the court XY plane, measured
from court +X toward +Y about +Z, in radians in `[−π, π)`. Neutral SMPL front is
[+Z](../../visualization/player_view/README.md#configuration-and-orientation). For a body-to-court
rotation, `physical_heading_rad` takes the azimuth of `R @ [0, 0, 1]` and requires
a horizontal norm of at least 0.10. `final_heading_rad` uses
`final_root_body_to_court` with `final_rotation_valid`. For the published v5 mesh baseline,
use the decoded renderer rotation on mesh-valid rows. `published_yaw_rad`
is the azimuth of the SMPL left axis.

Use measured COCO17 joints on the same frame. A hip pair (11, 12) or shoulder
pair (5, 6) needs both joints and at least 0.12 m of horizontal width. Each pair
defines a horizontal normal by crossing court +Z with right minus left. When
both pairs are usable, require their undirected axes within 35° and align the
hip normal to the shoulder normal before taking their normalized sum. A single
usable pair defines the combined axis when the other pair is unavailable.

The primary face cue is the horizontal vector from the midpoint of both ears
(3, 4) to the nose (0). Require all three points measured with at least two
common inlier cameras. Its absolute projection onto the normal must be at least
0.035 m and at least 65% of the horizontal cue length. The projection's sign
orients the normal. Apply the same test separately to the hip and shoulder
normals so either can remain available when the combined angle is undefined.
Every row is evaluated from that frame's measurements.

For the D0 sensitivity analysis, request `FaceRule.NOSE_EARS_OR_EYES` with
`heading_reference_columns`. Apply the same rule to the nose and the midpoint
of both eyes (1, 2) with a 0.020 m projection minimum. Prefer ears when both cues
agree, use the eyes when only they qualify, and abstain when their signs
conflict. Report D0 support alongside the primary rule.

| Columns | Units and validity |
| --- | --- |
| `reference_heading_rad`, `reference_hip_heading_rad`, `reference_shoulder_heading_rad` | Face-signed combined, hip and shoulder angles. NaN when undefined. |
| `{reference,reference_hip,reference_shoulder}_heading_reason` | First failure code for each angle, in the order specified below. |
| `{reference,reference_hip,reference_shoulder}_heading_face_keypoints`, `{reference,reference_hip,reference_shoulder}_heading_face_confidence` | Three COCO17 indices (nose, left, right) and their respective mean confidence across triangulation inliers. Undefined angles use −1 indices and NaN scores. |
| `{reference,reference_hip,reference_shoulder}_heading_support_views` | Minimum of the chosen face triple's common inlier camera count and the inlier counts of the torso joints used for that angle. 0 for an undefined angle. |
| `reference_joint_support_views` | Inlier camera count per measured COCO17 joint, 0 if unavailable. |
| `reference_hip_width_m`, `reference_shoulder_width_m` | Horizontal pair lengths before the width gate. NaN when either joint is missing. |
| `reference_torso_axis_valid`, `reference_torso_label_conflict`, `reference_heading_strong` | Combined unsigned axis support, opposite labelled normals when both pairs are usable, and strong signed combined support. |
| `reference_lr_swap_tested`, `reference_lr_swap_suspect`, `reference_lr_swap_suspected` | Tested and suspect masks `(P,T,V,4)` in camera and pair order `(5,6), (11,12), (1,2), (3,4)`. The last column reduces over camera and pair. |
| `heading_score_mask` | Fixed player-frame scoring eligibility, defined below. |
| `final_heading_rad` | Physical fitted front after the root gate. NaN on invalid or projection-degenerate rows. |

Reason precedence is 1 `TORSO_MISSING`, 2 `TORSO_TOO_NARROW`, 3
`TORSO_DISAGREEMENT`, 4 `FACE_MISSING`, 5 `FACE_INSUFFICIENT_SHARED_VIEWS`,
6 `FACE_INDETERMINATE`, 7 `FACE_CONFLICT`. With two face cues, use the deepest
available evidence when neither passes. Code 0 means a finite angle. The single
pair angles have no torso disagreement gate.

The swap check projects each measured pair into a camera that was an inlier
for neither joint. Each joint needs at least two other inlier cameras. Both
observations must pass visibility and have confidence ≥0.50, and both projections
must be in front of the test camera and at least 4 native pixels apart. Flag a
suspect pair when exchanging the two 2D positions reduces the mean of the two
pixel distances by at least 6 native pixels and by more than 35%. A false suspect
bit with a false tested bit represents unavailable evidence. The test diagnoses
the reference inputs and leaves all 2D labels and angles as measured. Association
and calibration still come from the original multiview run.

### Shared scoring mask

Use the primary nose-and-ears rule for B/R placement comparisons and downstream
motion evaluation. A strong row has a finite combined reference, both usable
torso pairs with consistent label signs, and neither frame nor ID ambiguity.
Each of the four torso joints and each of the three face points must have at
least two inlier cameras, mean inlier confidence ≥0.50, and inlier reprojection
RMS ≤8 native pixels. In the D0 analysis, either agreeing face cue may supply
the strong face support. Add the requirement that no tested camera/pair has a
swap flag to obtain `heading_score_mask`. Fix this mask from the observation
trace before running predictions. Keep these eligible rows in the denominator
even if a method misses a body segment or has no valid heading.

Report scored coverage per method as the intersection of the fixed mask and
finite physical headings. Use the intersection across all compared methods
for paired angular differences and report its size as well. Count recovered
and newly missing headings against the same fixed mask. Use the absolute
principal circular difference for reference agreement. Use adjacent valid
frames with a common nonnegative body segment for temporal comparisons.
Principal circular and SO(3) differences preserve small changes across ±π
and identical rotations under quaternion sign changes. Reference agreement
and swap flags provide observation diagnostics for an unannotated evaluation.

### Joining headings to rotations

`player_frame_keys(trace)` forms a `(P,T)` structured array from the v1 axes,
with fields `frame`, `time_s`, `raw_player_id` and `body_segment_id`. Index the
heading columns and `final_root_body_to_court` with the same keys. `frame` is
the original zero-based frame within the clip, `time_s` is the original
clip-relative time in seconds, `raw_player_id` comes from `player_ids`, and
segment −1 denotes no body input. Retain these fields when slicing or flattening
rows. Join within one clip or prepend the archive's `clip_id` across clips.

## Shared measures

Coverage records all-player and per-player-frame counts, with the common
eligibility cohort requiring a recovered body and enough weighted joints for
every player. Paired coverage gives recovery and new missingness. First-failure
counts use the stage order in `FAILURE_ORDER` to break ties for the exclusive
timestamp table. The inclusive timestamp table counts every represented reason
and can overlap. Missing runs stay inside one clip and player.

Excluded-camera reprojection leaves out the GVHMR source view and the observations
that contributed to the 3D fit. It reports joint exclusions and whole-frame
exclusions separately. Pass the used 2D observation mask for any additional 2D
fit. Tracking and calibration still use the shared four-view run. These are
diagnostic residuals with limits on independence.

Solver effort sums all numeric entries in each interval's `solver.work`,
including window updates, failed attempts and the full-interval refinement.
`work` reports the summed fields and the number of intervals with and without
work telemetry. `evaluations` reports legacy interval-level `nfev` and `njev`
only for intervals without `solver.work`.
