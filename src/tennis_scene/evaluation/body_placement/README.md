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
| `renderer_root_body_to_court`, `renderer_contract_delta_rad` | Rotation decoded on mesh-valid rows using the renderer composition. The delta compares this to the fitted physical rotation in radians. |
| `{source,fit,final}_step_rad`, `{source,fit,final}_angular_velocity_court_rad_s`, `{source,fit,final}_angular_acceleration_court_rad_s2` | SO(3) principal angle and spatial rotvec derivatives. Velocity at `t` uses `(t-1,t)`. Acceleration at `t` uses `(t-1,t,t+1)`. The suffixes `_z_rad_s[2]` and `_horizontal_rad_s[2]` give the signed court Z component and the XY norm. Source derivatives use body support, fit derivatives use pre-gate fit support, and final derivatives use the post-speed root mask. |

Unavailable float diagnostics use NaN. Rotation derivatives require adjacent
valid samples in one segment. The renderer uses `Rz(published_yaw) @ A @
R(encoded).T`, with `A` the SMPL Y-up to court Z-up conversion. For saved v5
E0 outputs, the study adds `saved_*_valid`, `saved_root_reason`,
`saved_root_position_court_m`, `export_mesh_valid`, `exported_root_body_to_court`,
`export_step_rad` and `export_contract_delta_rad`. Use the saved masks with the
v5 baseline and the exported rotation where `export_mesh_valid` is true.
The replay rotation and correction have their own masks. Each archive records its
format version, clip ID, FPS, benchmark manifest hash, scene hash and replay commit.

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
