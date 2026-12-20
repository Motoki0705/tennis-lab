# Saved scene inputs

[日本語](README.ja.md) · [简体中文](README.zh-CN.md)

`BallAnnotationImporter` reads saved task video annotations. `FixedGeometryImporter`
registers saved court detection, calibration, side and camera alignment as
external fixed inputs. Both publish new immutable scene artifacts through
`bind_import` / `publish_import`. Neither runs GPT, models, calibration, nor
training-data publication. Workflow/CLI composition belongs to the caller.

For a registered match clip, the annotation workflow writes the completed
worker revisions to `ai_annotation/ball_positions/clip_NNN.json`. The scene
import then reads that match document through the shared position reader and
checks it against the pinned camera media and worker request.

## Contracts

| Input | Scene artifact schema | Interpretation |
|---|---|---|
| Saved video per camera | `ball_annotations` v1 | Task-owned reader and usage masks |
| Annotation point pass-through | `ball_annotation_points` v1 | Unchanged coordinates; separate usable/observed/estimated masks |
| Annotation triangulation | `ball_annotation_trajectory` v1 | New 3D, contributing views, missing reasons and annotation provenance |
| Pinned fixed bundle | Existing geometry output schemas | External inputs; original dependencies retained as provenance |

The task [video contract, reader and usage API](../../../tasks/ball_detection/annotation/video/README.md)
remain authoritative; scene does not define another state table. Pass
`VideoAnnotationInput` values pinned by video registration, independently of the
annotation documents. The importer matches source byte identities, camera, image size,
FPS, complete clip frame axis and exact source PTS. Rows must cover
`[0, source.num_frames)`; the original video may be longer. Unprocessed rows are
rejected; completed `unknown` rows are accepted as missing.
Video bytes and decoded PTS are verified during registration; import does not decode video.

`BallAnnotationOutput` retains the task document, its original path and digest,
source PTS, native pixels, task point-kind strings (empty without a position),
and separate `position_usable`, `observed`, `estimated` masks. Confidence is
binary position acceptance, never a model probability. Supports, occlusion,
continuity breaks, notes and active-ball target semantics remain in the task
document. Stored derived fields are validated against the task API.

## Geometry and point policy

Observed and estimated positions both receive weight **1**. Annotation points
pass through unchanged. Triangulation uses all usable views with DLT and pixel
least-squares refinement. It applies **no smoothing, interpolation-duration
limit, reprojection-based view selection, speed/height bound, or minimum
trajectory-length gate**. The detector path applies LOESS and consensus to
observed points.

Fewer than two usable views produce a zero-filled missing point with
`missing_reasons="insufficient_views"` and rejection code 1. A failed geometric
solve (including degenerate rays or nonpositive depth) produces
`invalid_multiview_geometry` and the common solver-failure code 7. Missing
points contribute no views. `position_usable` records available inputs, including
single-view frames; `used_views` / `trajectory.inliers` record contributions to
valid 3D. All valid points use every available view. No input point is silently
removed. Reprojection errors are diagnostic only. The 3D artifact retains each
view's masks, point kinds, original annotation document/reference, and policy.

## Fixed bundle and usage

Use a pinned `tennis_lab_ball3d_fixed_inputs.v1` bundle with `bundle.json` and
`scene.json`; the format originates in the [evaluation bundle reader](../../evaluation/ball3d/bundle.py).
Supply the expected manifest digest explicitly. File/array checksums, source
identity, clip, camera order, calibration view indices, court frames, reference
camera and side/alignment consistency are checked before publication. Source
paths may relocate across machines; bytes, camera identity and timeline cannot.
The manifest's clip ID names the requested clip; the original scene's clip ID
and paths remain historical metadata.

`bind_nodes` requires load-only geometry nodes and makes them external leaves.
It does not attach old side/alignment artifacts to current ball points. New
descriptors retain the bundle reference, original artifact reference, original
identity/provenance/dependencies, and historical code provenance. The source
bundle is read-only and the destination store must be separate. No old ball
points or old 3D outputs are imported. Existing destination ball artifacts are
recomputed under the new annotation schemas.

The default `court_detection="stored_artifact"` requires original court arrays.
The supplied comparison bundle omits these arrays while retaining their
descriptors and the exact static court broadcast in calibration. Explicit
`court_detection="verified_calibration_frame0"` recovers frame 0 only when each
reconstructed NPY's shape, dtype and bytes match the original array checksum.
A mismatch fails; there is no automatic fallback or court inference.

```python
from src.tennis_scene.pipeline.imports.fixed_geometry import FixedGeometryImporter
from src.tennis_scene.pipeline.imports.video_ball_annotations import BallAnnotationImporter
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner

# source/store/nodes come from the caller's declared clip recipe.
# Geometry and ball_detection nodes must already be declared load-only.
fixed = FixedGeometryImporter(bundle_json, pinned_bundle_digest,
                             court_detection="verified_calibration_frame0")
balls = BallAnnotationImporter(annotation_paths, registered_inputs)
nodes = fixed.bind_nodes(nodes)
nodes = balls.bind_nodes(nodes)
fixed.publish(nodes, store, source)
balls.publish(nodes, store, source)
runner = ComponentRunner(nodes, store)
runner.run(targets=["ball_triangulation"])
result = runner.output("ball_triangulation")
```

Binding also pins expected import identities. Loading an older adopted artifact
after changing the requested bundle or annotation revision fails; import the
requested revision first. Final scene assembly accepts the shared ball-output
base contract; the binder declares its annotation trajectory port.

## Validation

```bash
bash .agents/ops/pytest_locked.sh -n 0 \
  tests/integration/tennis_scene/pipeline/test_imports.py \
  tests/integration/tennis_scene/pipeline/test_video_ball_imports.py \
  tests/unit/tennis_scene/pipeline/components/test_ball_points.py \
  tests/integration/tennis_scene/test_ball_annotation_imports.py
```

Small asymmetric synthetic cameras and independently projected known 3D points
cover saved video reads, estimated contributions, missingness, persistence, fixed
geometry without execution, changed inputs/arrays and equal-weight noisy-view
fitting. They do not establish real-video annotation accuracy or acceptance.

## External clip ball positions

The [match pipeline](../../README.md#試合を追加する) imports ball positions from
`ai_annotation/ball_positions/clip_NNN.json`. It checks the clip and ordered
camera grid against `clip.json` and binds the annotation to the prepared
`external_ball_camera_geometry` descriptor. The descriptor pins the fixed court
calibration, shared ball-based orientation and observation digests.

The import triangulates native pixel coordinates with the annotation geometry
policy above. It publishes a ball-only SceneResult v2 with an empty player
axis for the multiview body recipe, using a recoverable index and marker update.
The exported `external_ball` provenance pins the annotation SHA-256, stored
positions and geometry. `status_codes` indexes `status_labels` in camera/frame
order. `ball_vis` marks accepted positions, and `ball_rejection_code` distinguishes
insufficient views (1) and a failed geometric solve (7). [Position format](../../ball_positions.py)
