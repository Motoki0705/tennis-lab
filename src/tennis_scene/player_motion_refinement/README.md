# Player motion refinement

The offline CPU component takes a saved raw scene, verified body placement and
body parameters, and the matching observations and tracking timeline. It writes a
separate `refined_player_motion` v1 artifact using `ClipStore`. The Meiji replay
adapter reads the frozen `meiji_4cam/multiview-v5` inputs from the D0 evaluation
manifest. Renderer, Blender, and pipeline integration belong to the later
adoption stage.

## Replay a validation clip

Run from the repository root. Set `TRACKS` to the root of the saved integrated
tracking stores from #2445, ending in `integrated/meiji4`. Each clip's descriptor
must match the tracking ref from its v5 export lineage. The model assets named
by the placement descriptor and the pinned SMPL topology must be available.

```bash
mkdir -p outputs
git show 5259e16a97c0e209626f2d9fe33bee37f94cf7e1:knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json \
  > outputs/player-motion-evaluation-manifest.json
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m src.tennis_scene.player_motion_refinement \
  --benchmark data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5 \
  --manifest outputs/player-motion-evaluation-manifest.json \
  --tracks "$TRACKS" --faces ckpt/body_models/smplh/neutral/model.npz \
  --split val --clip video_000/clip_033 \
  --config E0 --config E1 --config E2 --config E4 --config E5 \
  --output outputs/player-motion-refinement-clip033
```

Use a new or empty output directory separate from the inputs. The CLI stages
the clip stores and reports together and publishes the directory after every
clip succeeds. Repeat `--clip` to select more clips, or omit it to replay the
specified split. Run long comparisons through the repository's local jobs runner.

| Configuration | Heading | Gap fill |
|---|---|---|
| E0 | Saved placement | Disabled |
| E1 | Circular One Euro | Disabled |
| E2 | Robust centered window | Disabled |
| E4 | Saved placement | Linear root and rotational SLERP |
| E5 | Saved placement | Local root GP and rotational SLERP |
| E6 | Robust centered window | Local root GP and rotational SLERP |

E1 uses the original clip timestamps, wrapped angular velocity and a causal
filter. `--one-euro-cutoff-hz` and `--one-euro-beta` control the cutoff. E2 uses
a circular pseudo-Huber data loss, observed torso confidence and reprojection
weights, and squared angular acceleration in physical time. `--a2-window-s`
selects 0.15 s or 0.30 s of centered context. `--a2-strength-s4` selects one of
three strengths. The bounded iteration count and all parameters are stored with
each result. [Casiez et al., One Euro Filter](https://gery.casiez.net/1euro/)

The rigid correction rotates the body around court +Z at the saved joint0 root.
The body +Z forward angle is distinct from the renderer's yaw of the body +X
left axis. The artifact derives renderer yaw and compensation from the same
body-to-court rotation. When v5 stores yaw through a mesh rejection, the adapter
recovers the tilt from the matched GVHMR source frames and camera. Where v5
stores both rotations, the adapter checks this reconstruction against the
renderer transform. Filtering skips frames with a forward projection below 0.10.

E4 and E5 require internal gaps of at most `round(0.20 * fps)` missing original
frames and observed anchors. They keep every available field and respect body
segments, source camera and frame order, court discontinuities, cuts, exit risk
and resolved identity. The v5 adapter uses the frozen clip gauge and timeline,
tracking and fragment evidence. Each frame without a measured tracking row is
marked as an exit risk. A gap crossing such a frame is rejected with `exit_risk`,
even when its two sides share an accepted ID. E5 fits the residual about a linear
bridge with a squared-exponential kernel, exact gap endpoints and noise on context samples.
`--gp-context-frames` and `--gp-length-s` provide six combinations. The GP acts
only where the root field is missing. E6 applies the E2 heading window before
the E5 gap fill, using the same options as the two separate conditions.

The v5 source uses 21 SMPL-X local rotations (63 values) in the stored body joint
order. Regeneration runs the verified SMPL-X model and its pinned SMPL topology
conversion, then centers vertices on the regressed joint0 and applies the
placed scale. The explicit `native_smpl_parameters()` adapter exposes a 69-value
SMPL vector with the same 21 body rotations followed by neutral left and right
hand rotations. The v5 geometry path uses its source representation. All
refined COCO17 joints are regressed from the same posed mesh and court transform.

## Freeze the test settings on validation

Save the selected settings and adoption thresholds as a UTF-8 JSON file and
record its SHA-256 in #2743 before running the test split. The file has three keys.

| Key | Required value |
|---|---|
| `schema` | `player_motion_validation_record_v1` |
| `settings` | Exactly the keys below, with the effective values for the planned test run |
| `adoption_thresholds` | A nonempty object mapping threshold names, including their units where applicable, to finite numbers |

Copy `benchmark_manifest_sha256`, `evaluation_manifest_sha256`, `faces_sha256`,
`code_sha256`, `configurations`, `seed`, `device` and `torch_threads` from the
validation comparison's top-level `metrics.json`. `configurations` contains the
full resolved filter and interpolation parameters for each selected condition.
Set `settings.clip_ids` to the planned test clip IDs in evaluation manifest
order. With no `--clip` filter, use the full frozen test split.

For `--split test`, supply the file with `--validation-record` and the digest
recorded in the issue with `--validation-record-sha256`. Use the chosen filter,
seed, clip and configuration options. Before loading a test clip, the CLI
verifies the input manifests, hashes the record bytes and matches every field in
`settings` against the run. The top-level report's `validation_record` contains
the matching SHA-256, `status: matched`, and the frozen `adoption_thresholds` for
the downstream adoption decision.

## Results and consumers

The output root contains `metrics.json` and a per-clip `metrics.json`. There is
one clip store per configuration. Call `storage.read_motion(store_path)` or
supply a specific artifact ref. The arrays use raw player ID order and the
original clip timeline. The metadata records the clip, original recording
frames, FPS, court gauge, raw archive and upstream descriptor hashes, body and
topology hashes, implementation commit and source digest, and configuration.
`RefinedPlayerMotion.mesh_court()` returns world vertices for selected valid
player-frames. `joints_court` stores the corresponding COCO17 mesh regression.
Raw measured COCO17 values, observation masks, and placement diagnostics stay
available as raw evidence.

Root, heading and pose each record validity and the `Origin` and `Method`
codes. The v1 codes reserve `recovered` for additional observations and
`predicted` for one-sided prediction. The included configurations emit
`observed_supported`, `corrected`, `interpolated` and `unavailable`. Field
evidence includes supporting views, anchors, latest known source frame, latest
refinement frame, gap frames, signed heading correction, and rejection code.
The recorded additional future access is measured from timestamps and excludes
lookahead already present in the saved reconstruction. For an interpolated
field it includes the right mesh anchor used to check eligibility and any later
sample used by that field, including GP context. Confidence describes
the original observations. This artifact has no uncertainty estimate.

Mesh coverage uses the selected player frames as its denominator. Reprojection
uses the fixed triangulation inlier 2D sites and reports missing points and the
common scored subset. The views are the input views. Angle acceleration and
jerk are computed on continuous segments and reported separately for raw
heading displacement below and above 90°/s over a centered 0.15 s window. This
grouping is descriptive. The optional `heading_evaluator` callback on
`metrics.natural_metrics()` accepts an external geometry-heading evaluator with
the pinned clip and refined motion.

Artificial cases use non-overlapping 44-frame windows with observed tracking,
at least three supporting views, at least 13 measured joints, torso residual
at most 30 px, and stable identity, body segment and forward projection. Each
window uses 17 separate perturbations at the same frame offset. The seed
controls the sign of the one-frame 90° spike and 180° reversal. The three
missing-field cases use 1, 3, 6, 12 and 30 frames. The reference is the original
estimate before corruption. Results include error, coverage, and both
boundaries' changes in velocity. These cases evaluate a saved state after HMR
and placement. Independent ground truth and detector-level dropout require
separate inputs.
