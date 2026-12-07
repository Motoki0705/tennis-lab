# Frozen ball 3D evaluation

[日本語](README.ja.md) · [简体中文](README.zh-CN.md)

For match data, `evaluation/splits.json` assigns clips to train, validation,
and test. `evaluation/player_identity.json` holds four-view visual identity
references and their tracking hashes for scoring automatic linking.
`evaluation/visual_hitters.json` records the visually confirmed hitter by shot
and match player ID, with a reason for each unresolved label. All three
documents use the match's clip names. [Match evaluation schemas](match.py)

`ball3d/` extracts verified inputs from saved component artifacts and replays
the standard ball trajectory on the CPU. See the [Meiji V6 sensitivity helpers](ball3d/README.md)
for coverage, observation degradation and retriangulation.

| Module | Contract |
|---|---|
| `bundle.py` | Extract and validate fixed inputs, original identities, source hashes and complete dependency descriptors |
| `contracts.py` | Selected-view method inputs and masked 3D results |
| `baseline.py` | Replay pinned detector observations through production consensus, LOESS and triangulation; independently check native-map decoding |
| `annotations.py` | Adapt strict user-reference selections into scoring-only arrays |

## Fixed inputs and provenance

`create_bundle` copies the source `scene.json`, the selected component descriptors
and their arrays, plus all transitive dependency descriptors for audit. It preserves
original paths, identities, code provenance and checksums. It never relabels a
historical store as a current pipeline run. The original store remains untouched.
Unselected dependency arrays are unnecessary for replay and are not copied.

The loader validates the source document, descriptor lineage, file inventory,
array checksums/types, camera/frame axes, evidence window provenance, court side,
calibration and observation masks. It requires `ball_points` v5 with the `current`
selector. Annotation/import origins and undeclared files
are rejected. Pin the externally recorded manifest digest through
`load_bundle(path, expected_sha256=...)` when exchanging a bundle. Bind relocated
videos explicitly by camera ID with `verify_videos`; historical video paths are
provenance, not automatic lookup locations.

`FixedInputBundle` belongs to the evaluation side. Its `baseline_reference` is a
saved method prediction used only for replay verification. Pass only its `inputs`
to methods. Neither the reference, annotations, annotation missingness nor store
paths are present in `MethodInput`.

## Baseline replay

Each view contains its aligned camera, local calibration/side, model evidence,
pinned post-threshold/gate detector observations, accepted ball points and their
recorded replay settings. Coordinates are native video pixels. Raw heatmaps retain
their own H/W grid; candidate pixels use the detector's W−1/H−1 convention.
All inputs preserve the complete, zero-based source timeline and read-only arrays.

`ViewInput.court` retains camera-local raw KP14 pixels, detector scores/validity,
source homography selection and template orientation on actual measured frames
(frame 0 here). Fitted/broadcast court geometry is not a raw observation. Camera,
frame, native-size and field mismatches are errors. The original bundle contains
these raw KP records in its validated calibration diagnostics.

Raw LINE observations have a typed representation, but the historical store saved
only LINE support summaries. `court.lines is None` carries an explicit
`line_missing_reason`; summaries are never converted into measurements.
Use `court.require_lines()` or `load_bundle(..., require_court_lines=True)` to
require LINE measurements. The baseline uses the fixed calibrated cameras.

Results contain court-metre `positions (T,3)`, `valid (T)` and
`used_views (V,T)` in explicit `camera_ids` order. Invalid coordinates are zero;
valid points require at least two used views. Optional fields are PSD covariance
`(T,3,3)`, changed cameras, per-camera offsets in seconds and diagnostics.

The baseline reuses pinned decoded/gated observations and recomputes production
consensus, LOESS and triangulation. `verify_baseline` separately re-decodes saved
native maps and compares source points, positions and masks. Its receipt states
numerical tolerances and bitwise equality separately. `without_loess` retains the
same consensus mask and raw accepted detector coordinates, isolating LOESS rather
than changing which observations are accepted.

## Reference labels

`annotations.py` is a thin adapter over the strict [user-reference reader](../ground_truth/README.md).
`load_annotations(path, bundle, expected_sha256=...)` builds `ReferenceIdentity` from
verified bundle inputs and video hashes, calls `load_user_reference`, and selects
explicit camera/frame axes through `UserReference.select`. There is no second JSON
schema or provenance validator. Source CSVs must remain beside the reference JSON.

## Reproduction and tests

The [foundation evaluation record](../../../knowledge/nodes/tennis_scene/000033-run-ball3d-foundation-review-20261103.md)
pins the code revision and command for reproducing the archived comparison.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -n 0 \
  tests/unit/tennis_scene/evaluation/ball3d \
  tests/unit/tennis_scene/pipeline/test_artifact_codec.py \
  tests/integration/tennis_scene/test_ball3d_bundle.py
```
