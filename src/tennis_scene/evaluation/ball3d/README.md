# Meiji four-camera ball evaluation

The four-camera API runs the all-view 2D readout and the four leave-one-camera-out
(LOCO) folds on one pinned clip. Each fold selects observations and reconstructs
from three camera streams, then scores the projection in the fourth camera. The
[historical three-view bundle](../README.md) retains its original schema and folds.

## Freeze the court geometry

`loco_geometry` takes the 69-clip multiview-v4/v5 manifest, the #2363 clip
component stores, and the pinned shared court and line drift artifacts. It verifies
the camera/media identity and active dependency descriptors of `court_calibration`
and `player_selection/*`. It pools the saved players' footpoints using the
existing shared-side rule. A failed calibration, failed video decision, or
decisive local contradiction produces a reason on the inventory row. The
production shared-court warning policy admits unobservable drift with warnings.
Local player side uncertainty also carries a warning when the pooled decision
passes. The resulting geometry and these decisions are fixed across methods.

```bash
.venv/bin/python -m src.tennis_scene.scripts.build_loco_geometry \
  --benchmark "$benchmark_root/manifest.json" --benchmark-sha256 "$benchmark_sha256" \
  --archived-clips "$archived_dataset/videos/video_000/clips" \
  --court-store "$shared/court-video-shared-acceptance-20261117/store" --court-sha256 "$court_sha256" \
  --drift-store "$shared/court-video-drift-lines-20261117/drift-store" --drift-sha256 "$drift_sha256" \
  --output "$new_inventory_directory"
```

The archive inputs are the #2363 stores and the two court artifacts pinned in its
[run condition](../../../../knowledge/runs/run-i2363-trt-player-video/condition.json).
Record the returned inventory digest with the evaluation inputs and pass it to
`load_geometry_inventory`. The inventory includes the declared split, calibrated
cameras or failure for every clip, side decision evidence, and court/drift pins.
Admissibility concerns the geometry at this stage. The detector evidence manifest
provides the separate accounting of model inputs.

The shared court (#2191) comes from court KP/LINE on RGB and the drift revision
comes from court-line measurements. #2241's published half-turns were estimated
from detector ball points for all four cameras. The external ball import used
that decision to qualify the 55 reused player alignments and to orient the 14
fallback geometries. The 55 original alignment lineages themselves have only
court/player ancestors. The four-camera preparation reads court calibration and
player tracks from those parent stores and computes the common turns independently
of the published alignments, the #2241 ball decision and the external positions.
[Court and drift evidence](../../../../knowledge/nodes/court_detection/000078-run-court-video-drift-lines-20261117.md) ·
[#2241 run](../../../../knowledge/runs/run-court-side-video-shared-20261118/reproduce.md) ·
[External ball import](../../../../knowledge/runs/run-meiji-external-ball-20261124/README.md)

## Run methods on the fixed evidence

- Adapt the detector cache to four ordered `ModelBallView` records on the complete
  source frame axis. `save_loco_evidence` records one digest per camera, the
  checkpoint digest, and the clip/media identity. `load_loco_evidence` requires an
  externally pinned manifest digest. Raw top-1 validity is defined by the fixed
  score threshold before temporal filtering. Where supplied, candidate slot 0
  is that same raw argmax. The eight-slot candidate pool carries separate
  available and score-eligible masks. The native heatmap object and timestamps
  in seconds are optional model inputs.
- Call `run_loco(geometry, evidence, make_selector, method=..., method_config=...,
  code_commit=...)`. The factory creates independent selector state for each
  run. The selector receives ordered `LocoMethodInput.views` containing only
  the selected aligned cameras and their model data. Keep the adapter and selector
  closed over method settings, with all ball data supplied through these views.
  `raw_argmax` is the raw baseline. Adapt other selectors to
  `SelectedBall2D(camera_id, uv_px, observed, confidence, ...)` with source pixels and actual
  observation masks. Supply pre-LOESS positions when available, on the same
  observed mask. Keep estimates outside the observed stream.
- The runner uses the production ball triangulator (20 FHD-equivalent px,
  five-frame minimum, production speed gate) and the pinned geometry for every
  call. Each fold records the retained camera evidence digests,
  selection, inlier/validity masks and CPU and elapsed time. `save_loco_run` and
  `load_loco_run` use typed, checksummed artifacts. Start a separate process per
  method when measuring peak RSS, and record GPU detector time and selector
  lookahead alongside the method configuration.

## Score and compare

Load scoring references after predictions. `MeijiBenchmark.load_external`
verifies the pinned `clip.json`, the external JSON digest and the source axes.
Maintain the trusted mapping of external JSON hashes to benchmark media hashes
when freezing inputs, since external JSON carries filenames and frame indices
only. The external 2D reference (外部2D参照) exposes separate `observed`,
`estimated`, `candidate_supported` and `interpolated` strata. `observed`
requires an in-frame point marked visible. `approved_all` reproduces the
original import's in-frame coordinate policy.

The AI visual audit loader takes one JSON object per clip. Use the serialized
`ReferenceIdentity` for `identity`, and pin the file checksum. A sample row
on that exact source timeline is shown below.

```json
{"camera_id": "cam1", "frame_index": 216, "state": "visible", "center_px": [612.5, 301]}
```

The top-level keys are `schema` (value `ball_2d_visual_audit.v1`), `identity`
and `rows`. Use `center_px: null` for `confirmed_absent`, `out_of_frame`,
`occluded` or `unknown`. Only confirmed absence and reviewed out-of-frame
supply negatives. Unreviewed positions and omissions remain outside the
positive and negative sets. The external reference supplies no verified negatives.
For an anonymized marked answer, resolve the mark to its native pixel center
after the answers are frozen. A review of an invisible ball with unknown
whereabouts is `occluded` or `unknown`.

`score_loco` checks geometry, clip/media, model and per-fold digests. It reports
these metrics per clip, with `None` for an empty denominator.

- 2D matching uses a strictly less than 4 source-pixel Euclidean distance,
  following the default `BallDetectionMetrics` rule. A wrong location on a
  visible frame counts as one FP and one FN. Triangulation, candidate validation
  and the 2D readouts use native bounds `0 <= x < W` and `0 <= y < H`. Outside
  positions count as missing in both pre- and post-LOESS readouts. Each readout's
  `out_of_frame` counts observed positions outside those bounds in the scope.
  Overall output rate uses all camera-frames in the scope. Scored output rate
  uses known positions and confirmed absences. Recovery, false rejection and
  regression use visible frames with wrong or correct raw output as the relevant
  denominator.
- The oracle uses the fixed available/eligible candidate masks. Optional
  missing candidate columns yield unavailable oracle counts for those views.
  The same predictions yield gross rates above 10/20/40 FHD-equivalent px,
  scaled by image diagonal. Single and consecutive measured gross errors use
  the source camera timeline within the current scoring scope.
- LOCO reports source-pixel median/p90/p95 conditional on projection, and
  coverage and failures on the fixed reference mask. A failure has no 3D
  point, an invalid (including off-image) projection, or a distance strictly
  above 20 FHD-equivalent px. The all-view 3D valid rate uses the full timeline.
- `MeijiBenchmark.load_events` reads the pinned v4/v5 annotation columns.
  The shot, bounce and net contact windows cover ±3 source frames. The away
  scope covers the annotated time outside the union. `summarize_cohort`
  pools over the fixed split, includes geometry failures and requires one
  output for every geometry-qualified clip. Use explicit empty model streams
  for clips where the detector produces no candidates.
- `paired_loco_summary` compares cameras/frames with common, newly available
  and lost projections and records the crossing of the failure boundary.
  `paired_bootstrap` resamples whole clips with both methods tied to each draw
  and reports candidate-minus-baseline intervals for pooled observed 2D F1,
  LOCO coverage and failure rate. Both functions take the same geometry
  inventory and explicit `split` as `summarize_cohort`. Each method must supply
  one score for every geometry-qualified clip in that split.

For downstream event scoring, build each condition's scene from its ball result
and the same pinned player arrays, then run the existing
`event_detection.method=rule` with identical thresholds (or call
`analyze_scene_events` with those thresholds). For fold event predictions use
only the reconstructed fold ball and player-only inputs, with the same player
availability across conditions. Group the predicted original frame indices
by clip and kind and pass them to `score_rule_events` with the scoring-only
event references. It reuses the existing one-to-one event matcher at ±2 frames
and reports P/R/F1, timing error and support. The `net` class represents contact.

## Compare two 3D timelines

Use [coverage.py](coverage.py) to align a detector trajectory to another frame
grid. A donor supplies a half-open time interval, its FPS and separate masks
for detector-supported and available XYZ. Reference times must be a finite,
strictly increasing `float64` vector. The nearest sample within the
owning donor must be within half a frame. For an equal distance, use the earlier
frame in that donor, allowing for roundoff of `1e-9` of a frame.

Adjacent endpoints that differ by at most `1e-9` times the shorter frame period
share a single split on the reference grid. The later donor's start defines
that split with the same roundoff allowance. A reference frame on the shared
boundary belongs to the later donor even if its sample is missing. Gaps and
times outside donor intervals remain missing. Overlaps with any earlier
interval beyond the roundoff allowance are rejected. After applying the
allowance, each interval must retain positive width and the intervals must
remain ordered and disjoint.

`compare_ball` measures recall against all valid reference frames and computes
errors in meters on their intersection. `summarize_ball_coverage` pools frames
before reporting recall and error quantiles. Use `span_coverage` on the detector
mask to count observed frames and the longest gap in a reference interval.

## Diagnose observation losses

`match_donor_frames` uses the same clock alignment for 2D evidence and 3D
tracks. It returns the source index in input order and its local frame index.
Both indices are `-1` when there is no aligned sample.

[stages.py](stages.py) keeps the source of each view's reference. It prefers
in-image 2D labels and projects valid 3D through the fixed camera for missing
labels. `match_view` checks whether a valid saved peak is near the reference
and whether its selected cell and its coordinates before and after LOESS remain
near. `measure_stages` attributes each absent observed 3D point to the first
stage without two supporting views. This attribution requires valid 3D truth
and at least two usable 2D references. It reports position errors in meters for
the intersection of observed 3D and valid 3D truth.

[acceptance.py](acceptance.py) attributes each near candidate view to the first
failed 2D acceptance stage among top score, score threshold, linear gate,
consensus and LOESS. It also identifies the first stage where a frame loses
two-view support. The caller supplies the stage masks on the same camera and
time axes.

[degradation.py](degradation.py) prepares annotated ball inputs for sensitivity
evaluations. Intersect a detector's observed mask with the annotated samples using
`retain_annotations`. Combine the mask with `event_windows` to restore annotation
around selected reference events. `eligible_gap_anchors` and `event_gap` define
gaps of equal length before and after an event and retain the event frame.
`uniform_missing` samples a rounded fraction of observed frames without
replacement. `gaussian_error` and `outlier_error` change the observed XYZ
coordinates in meters and preserve the validity masks. Pass a seeded NumPy
generator for repeatable comparisons.

To evaluate fixed-camera candidate selection, use
[selection/multiview.py](../../pipeline/components/ball/selection/multiview.py).
It ranks two-camera DLT hypotheses by their view support, reprojection residual
and detector scores, with optional support from nearby timestamps. It returns
saved candidate slot indices and can gather those observations for the existing
3D reconstructor. Inputs are the synchronized pre-threshold peaks, calibration
and timestamps for a continuous range.
