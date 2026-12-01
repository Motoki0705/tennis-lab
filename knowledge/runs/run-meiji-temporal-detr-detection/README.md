# Meiji 4-camera temporal DETR detection

Compare candidate temporal detectors with the published single-frame controls on the fixed Meiji player reference. All conditions use the same 6,844 scoring images, 26,276 eligible player boxes and native-pixel IoU assignment. The reference uses placed SMPL projections and labels selected players. Recall and geometry diagnostics describe agreement with this partial reference. Precision, AP, standard HOTA and IDF1 are unavailable. [Study scope](https://github.com/Motoki0705/tennis-lab/issues/2707) · [Reference and diagnostics](../../../src/tennis_scene/evaluation/player_pose/README.md)

## Inputs and decisions

- `protocol.py` pins both manifests, the 24 sources, the eight single-frame conditions and the analysis thresholds. Stride 1 consumes all 13,656 display frames, independently for each clip and camera. Stride 2 is a PT16 sensitivity condition that consumes exactly the 6,844 planned scoring images at nominal 29.97 fps. The published grid changes phase at 500→501 in clips 004 and 028. Report the ordered source indices and use their true per-frame timing. All six clips start at scoring frame zero. Actual external warm-up is zero source frames.
- Evaluate decoder person rows before lifecycle filtering. Detection and tracking queries are included with their query kind. Native tracks receive their own JSONL header and condition. The sidecar stores the exact frame and row order of both outputs, the decoder row index for linked native tracks, track ID and origin, and the last consumed source frame at emission. An output that official boundary policy suppresses needs an explicit reason. Its fixed-cohort projection is an empty prediction row. `SeriesLedger` checks the reset and input/output boundary and `write_condition()` publishes the checksummed projections and sidecar together.
- Use the published candidate scores and a second comparison at person score ≥0.50. Approved difficulty settings are 10 px for image edge, IoU >0.10 for reference pair overlap, 0.10 mean box height for crossing order, and 0.296 / 1.179 mean box heights per second for motion. Duplicate candidates use IoU ≥0.50. Merge candidates use both reference coverages ≥0.70 and envelope IoU ≥0.50.
- Report miss runs and state-recovery delays on the scoring sample sequence. The reference has no three consecutive eligible source frames for one player and view, so complete native-frame miss runs are N/A. Physical reappearance delay is N/A because the reference only observes the scoring grid and visibility states.
- Use a paired cluster bootstrap with 10,000 draws, seed 2707, and clip × camera × player clusters. For each stratum and IoU, choose the highest pooled-recall single-frame condition and use ascending condition ID for ties. Use the same named condition across draws. Differences are percentage points. Apply the rule in order: lower 95% limit >0 is superior, upper limit <0 is inferior, interval strictly inside ±1.0 point is equivalent, and other intervals are inconclusive. Repeat for both score modes and both IoU cutoffs.

## CPU reproduction

Run from the repository root. `outputs` is the worktree output directory. The archived prediction and accuracy files are read from the shared comparison outputs.

```bash
run=knowledge/runs/run-meiji-temporal-detr-detection
bench="$PWD/data/tennis_multiview/processed/meiji_4cam/benchmarks"
artifacts="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.worktree-outputs"
out="$PWD/outputs/meiji-temporal-detr-detection"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

for stride in 1 2; do
  .venv/bin/python -B "$run/media_plan.py" --cohort "$bench/multiview-player-evaluation-v1" \
    --source "$bench/multiview-v1" --stride "$stride" --output "$out/inputs-stride-$stride.json"
done
.venv/bin/python -B "$run/score_baselines.py" --cohort "$bench/multiview-player-evaluation-v1" \
  --artifacts "$artifacts" --output "$out/baselines.json"
```

The CPU report verifies published prediction and accuracy hashes and reproduces the overall Recall at both IoUs before publishing temporal and stratified diagnostics. It contains the cluster comparisons and the best condition selected for each metric. [Archived evidence](../run-meiji-player-model-comparison/comparison-evidence.json)

## Queue speed reproduction

Run the command below in the shared training queue with `--resource all`. Define the variables above in the queued environment and use a fresh output directory. The worker runs one process per pinned condition, with PyTorch four threads, OpenCV one thread, batch one and the published detector settings.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
.venv/bin/python -B -u "$run/speed.py" --cohort "$bench/multiview-player-evaluation-v1" \
  --source "$bench/multiview-v1" --artifacts "$artifacts" --output "$out/speed" suite
```

The speed manifest uses `003/cam0 0–129`, `004/cam3 200–329` and `028/cam1 550–679`, in that order. Each block has 30 prefix frames and 100 steady samples. The harness also performs its cold call and 30 initial warm-up calls. `short.json` holds the full synchronized measurements and `steady.json` aggregates the 300 steady samples. `long.json` records load, first output, processing time, total wall time with streaming decode, and NVML and allocator memory through all 1,288 frames of `028/cam3`. The sequential model integration will use the same media manifest and step receipt, with reset before every series. [Original benchmark harness](../../../src/utils/inference_benchmark.md)
