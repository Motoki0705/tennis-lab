# Player detection and COCO17 evaluation

Use the published manifest SHA-256 to load the common 2D reference and the fixed body recovery requests.

```python
from src.tennis_scene.evaluation.player_pose.bundle import (
    load_body_input_manifest,
    load_reference_frames,
)
from src.tennis_scene.evaluation.player_pose.scoring import (
    FrameKey,
    Predictions,
    score_players,
)

references = load_reference_frames(bundle_path, expected_sha256=manifest_sha256)
predictions = {
    FrameKey("video_000/clip_003", "cam0", 120): Predictions(
        boxes_xyxy,
        detection_scores,
        pose_result.keypoints.detach().cpu().float().numpy(),
    )
}
report = score_players(references, predictions)
body_inputs = load_body_input_manifest(bundle_path, expected_sha256=manifest_sha256)
```

Each `Predictions` holds one image's person boxes in native-pixel xyxy, one detection score per box and optional aligned `(N,17,3)` native-pixel x/y/confidence rows. Empty or omitted predictions count as misses. The loader returns every cohort image, including images with no eligible players. Prediction keys outside that cohort are rejected. Provide the same image-to-prediction mapping for all variants. Pass `box_margin` explicitly to the loader for sensitivity analyses with fixed eligibility masks.

## Metric definitions

- Each image uses one-to-one IoU matching. The assignment maximizes the count at or above the cutoff before maximizing summed IoU. Every assignment uses the same candidate order, including assignments after a detection score cutoff. Candidates sort by descending detection score, ascending lexicographic `(x_min, y_min, x_max, y_max)`, then ascending lexicographic COCO17 x/y/confidence in joint order, with NaNs last. Among candidates with the same assigned IoU for a player, the one-to-one assignment prefers earlier candidates in that order.
- Recall at 0.50 and 0.75 is matched eligible players divided by all eligible players. Each score cutoff filters boxes and reruns matching. Matched IoU, miss rate and candidate-minus-reference xyxy errors use IoU 0.50. Extra or duplicate detections have unknown label status. Precision and AP are unavailable for this partial reference.
- Pose follows the unfiltered IoU 0.50 assignment. A predicted joint needs finite x/y/confidence and confidence above the policy cutoff (zero by default). OKS uses the [COCOeval sigmas and kernel](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) with the pseudo-box area, and averages across scoreable people. PCK divides each distance by the square root of that area and pools scoreable joints at thresholds 0.10 and 0.20. Both metrics treat missing joints as failures. Pixel distances have a measurement only where both joints exist. Their sample counts and the fraction of predicted eligible joints accompany each summary.
- The coverage report includes every scoreable joint of every eligible person. The matched-only report includes those with an associated box. Player IDs are scoped to clips. Size strata use pseudo-box height `<80`, `[80,160)`, and `≥160` native pixels by default.

See the [Meiji run bundle](../../../../knowledge/runs/run-meiji-multiview-player-evaluation/README.md) for reference generation, prerequisites and the quality gate.

## Temporal detection diagnostics

`temporal_detection.prepare_reference()` takes the full scoring image cohort and an explicit context for each `FrameKey`. The context provides source presentation time, image size and any known visibility state. Each player's timeline is local to its clip and camera. A pair of successive scoring images can contribute a transition when both player boxes are eligible and the source frame gap is within the policy. Missing references, oversized gaps and series boundaries end the span. The source frames between scoring samples have unknown status.

`evaluate_detections()` uses the existing whole-image one-to-one assignment for each score floor and IoU cutoff. Stratum recall uses all eligible boxes in the stratum as its denominator, including misses. Size uses the existing box-height cutoffs. Near pairs use reference-to-reference IoU, image edge uses the minimum box margin in pixels, and partial occlusion uses the supplied reference state. Motion is reference-center displacement divided by mean reference height and true elapsed time, with the stratum attached to the second observation. Crossing episodes are consecutive eligible overlapping pairs whose horizontal order changes after applying the configured center-distance tolerance.

- A miss run is consecutive missed scoring samples within an eligible span. Length and elapsed time from the first miss sample to the following hit are reported for runs bounded by hits. The report also gives the total number of runs and the left- and right-censored counts. The run belongs to the stratum at the first miss.
- For a known state followed by a cleared, eligible sample, state recovery starts on that eligible sample and ends at the first hit in the span. Hits at the start have zero delay. An eligible span ending before a hit censors the delay. The report includes opportunities, censored counts and the distribution of observed delays for each state.
- Box continuity on crossing pair samples requires two distinct matched detections at IoU 0.50. A merge candidate must cover the configured fraction of both reference boxes and match their enclosing rectangle, on pair samples without independent matches. A duplicate candidate is an unassigned box above the configured overlap cutoff for exactly one eligible box, which must already have a match. These are geometric diagnoses of the labelled players.
- Residuals use pairs of successive eligible samples with matches at IoU 0.50. Center displacement subtracts the reference displacement and uses mean reference height as the normalizer. Scale uses absolute changes of log width and height ratios. Residuals are grouped by their ending sample and include eligible and matched pair counts. Call `summarize_residuals()` with a shared hit mask for paired comparisons.
- ID diagnostics use observed track rows. The optional aligned camera-local ID array uses `-1` for an unconfirmed ID. Switches use adjacent matched samples with two known IDs. Fragmentation and recapture ID change use successive matched observations with known IDs separated by at least one eligible miss in the same span. Consistency divides observations carrying the dominant ID by observations with a confirmed ID in each clip, camera and player. The aggregate pools those counts.

`detection_bootstrap.compare_recall()` resamples paired clip × camera × player clusters within a stratum and pools matched and eligible counts for each draw. The eligible clusters contain at least one reference in that stratum. It selects the single-frame baseline by highest pooled recall per stratum and IoU, then by ascending condition ID for ties. The chosen identity is fixed across draws and returned with the point differences and percentile intervals. [Meiji policies and reproduction](../../../../knowledge/runs/run-meiji-temporal-detr-detection/README.md)
