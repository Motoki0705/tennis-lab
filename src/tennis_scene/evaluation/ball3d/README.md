# Ball observation sensitivity

These helpers compare trajectory coverage, apply controlled perturbations and retriangulate the frozen Meiji V6 observations.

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

`match_donor_frames` uses the same clock alignment for 2D evidence and 3D
tracks. It returns the source index in input order and its local frame index.
Both indices are `-1` when there is no aligned sample.

## Perturb observations

[degradation.py](degradation.py) prepares annotated ball inputs for sensitivity
evaluations. Intersect a detector's observed mask with the annotated samples using
`retain_annotations`. Combine the mask with `event_windows` to restore annotation
around selected reference events. `eligible_gap_anchors` and `event_gap` define
gaps of equal length before and after an event and retain the event frame.
`uniform_missing` samples a rounded fraction of observed frames without
replacement. `gaussian_error` and `outlier_error` change the observed XYZ
coordinates in meters and preserve the validity masks. Pass a seeded NumPy
generator for repeatable comparisons.

## Retriangulate Meiji V6 observations

`read_ball_fit_input` in [retriangulation.py](retriangulation.py) verifies the pinned clip and reads its native-pixel observations, visibility masks and aligned cameras from `multiview_scene_inputs`. `BallFitInput.fit` applies the annotation triangulation policy to supplied pixels and masks on those same camera and frame axes.
