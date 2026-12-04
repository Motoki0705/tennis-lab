# Meiji 4-camera temporal DETR detection

Compare candidate temporal detectors with the published single-frame controls on the fixed Meiji player reference. All conditions use the same 6,844 scoring images, 26,276 eligible player boxes and native-pixel IoU assignment. The reference uses placed SMPL projections and labels selected players. Recall and geometry diagnostics describe agreement with this partial reference. Precision, AP, standard HOTA and IDF1 are unavailable. [Study scope](https://github.com/Motoki0705/tennis-lab/issues/2707) · [Reference and diagnostics](../../../src/tennis_scene/evaluation/player_pose/README.md)

The fixed-cohort study covers seven PT16 temporal conditions, one qualified MeMOTR TRT16 condition and ten single-frame accuracy controls. The same-job speed repeat measured thirteen conditions. [Results and limits](RESULTS.md) · [Receipts and artifact hashes](followup/evidence.json)

## Inputs and decisions

- `protocol.py` pins both manifests, the 24 sources, the original eight single-frame conditions and the analysis thresholds. The two Co-DINO accuracy conditions are pinned in `baseline_inputs.py`. Stride 1 consumes all 13,656 display frames, independently for each clip and camera. Stride 2 is a PT16 sensitivity condition that consumes exactly the 6,844 planned scoring images at nominal 29.97 fps. The published grid changes phase at 500→501 in clips 004 and 028. Report the ordered source indices and use their true per-frame timing. All six clips start at scoring frame zero. Actual external warm-up is zero source frames.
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

### Co-DINO controls

Set `codino_source` to the absolute path of #2702's `co-detr-dinov3/full-v1` output. The source is opened read-only. Obtain the pinned Git object with `git fetch origin pull/3197/head` if necessary. The comparison adds both Co-DINO models to the bootstrap baseline pool in both score modes and checks every field of each Co-DINO score receipt before running the time diagnostics. [Co-DINO results and source hashes](CODINO_BASELINES.md)

```bash
.venv/bin/python -B "$run/baseline_inputs.py" --source "$codino_source" --output "$out/codino-stage1"
.venv/bin/python -B "$run/score_baselines.py" --cohort "$bench/multiview-player-evaluation-v1" \
  --artifacts "$artifacts" --codino "$out/codino-stage1" \
  --output "$out/codino-comparison-v1/baselines.json" --table "$out/codino-comparison-v1/comparison.csv"
```

## Queue speed reproduction

Run the command below in the shared training queue with `--resource all`. Define the variables above in the queued environment and use a fresh output directory. The worker runs one process per pinned condition, with PyTorch four threads, OpenCV one thread, batch one and the published detector settings.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
.venv/bin/python -B -u "$run/speed.py" --cohort "$bench/multiview-player-evaluation-v1" \
  --source "$bench/multiview-v1" --artifacts "$artifacts" --output "$out/speed" suite
```

The speed manifest uses `003/cam0 0–129`, `004/cam3 200–329` and `028/cam1 550–679`, in that order. Each block has 30 prefix frames and 100 steady samples. The single-frame harness also performs its cold call and 30 initial warm-up calls. `short.json` holds the full synchronized measurements and `steady.json` aggregates the 300 steady samples. `long.json` records load, first output, processing time, total wall time with streaming decode, and NVML and allocator memory through all 1,288 frames of `028/cam3`. [Original benchmark harness](../../../src/utils/inference_benchmark.md) · [Continuous-input baseline results](baseline-speed-results.json) · [Timing investigation](BASELINE_TIMING.md)

### Same-job speed comparison

Use one shared training queue job with `--resource all` for `paired_speed.py`. Its fixed order interleaves the two standard stride 1 PT16 temporal models with eight existing single-frame controls and Co-DINO Swin-L and ViT-L PT16 at batch 1. A single interleaved pass spreads the model families across the run and limits GPU time. Each condition executes in a fresh process, including each Co-DINO model. The common short path calls each model exactly 390 times, with 30 prefix calls and 100 steady calls per window. The temporal cases additionally profile the long sequence for state persistence. [Execution order](paired_speed.py) · [Co-DINO adapter and assets](CODINO_BASELINES.md)

Set `codino_assets` to the read-only absolute path of the copied asset tree in `.worktree-outputs/parent-2707-issue-2707-primary/codino-assets-from-2702`. The Co-DINO cases use the pinned `codino.py` from `829cda0d08fde4b5347a26e28a565d8f7c31266a`, its original resize and allocator checks, and OMP/MKL 4, OpenBLAS 1, Torch 4 and OpenCV 1. Asset verification precedes the timed window. The existing DINO and RF-DETR TRT16 controls retain their published settings.

Before and after each attempt the runner records UTC, loadavg, top CPU processes and the GPU compute process list. The interval sampler uses per-process CPU deltas every two seconds and excludes the benchmark process tree. Two consecutive intervals with external processes totaling at least one logical core flag contention. A sustained one-core burden can compete with the four Torch threads or the one OpenCV thread. One burst by itself leaves the timing eligible. Another GPU compute process at either boundary also flags contention. A flagged successful attempt is measured once more. The selected receipt retains its load status and the first attempt remains on disk. The Pareto calculation uses timings with observed clean load. Conditions with incomplete observations or persistent contention remain in the report with an exclusion reason. The sampler can miss a process that starts and exits between two reads.

```bash
# Define assets and TENNIS_LAB_DINO_EXTENSION as in the temporal condition setup.
paired_job=(env "PYTHONPATH=$PWD"
  "TENNIS_LAB_DINO_EXTENSION=${TENNIS_LAB_DINO_EXTENSION:-}"
  "$PWD/.venv/bin/python" -B -u "$run/paired_speed.py"
  --cohort "$bench/multiview-player-evaluation-v1" --source "$bench/multiview-v1"
  --artifacts "$artifacts" --assets "$assets" --manifest "$out/speed-inputs.json"
  --codino-assets "$codino_assets"
  --temporal-python "$assets/temporal-adapter-venv/bin/python" --output "$out/paired")
"${paired_job[@]}" --plan-only
printf -v paired_payload '%q ' "${paired_job[@]}"
```

Use the same output folder and unchanged plan to resume failed cases. The suite retains the original queue job ID on each successful case. An interrupted run can therefore produce a suite with several job IDs. The Pareto command requires a single job selection and records exclusions from the other jobs. Use a fresh output folder to measure a complete comparison group together.

The eight archived controls used 390.19 s of synchronized step wall and 47.33 s to load. Their CUDA event intervals total 193.11 s. The two standard PT16 temporal models bring the projection to 14.5–16.3 minutes. Scaling the previous Co-DINO steady means to 390 inputs adds about 11.8 minutes before Co-DINO model loads. Decoding, asset verification, process startup and telemetry add wall time. One repeat per contended case can add up to another pass. [Control traces](baseline-speed-results.json) · [GPU qualification](TRT16.md#qualification-results)

### Same-job speed repeat

The repeat adds the qualified MeMOTR TRT16 engine to the previous twelve conditions. Use a fresh output directory and an exclusive `--resource all` job. The job requires a completed full-cohort MeMOTR TRT16 accuracy job at the same HEAD with the same parity receipt. It runs the fixed order once and the reverse order once, with a fresh process per condition in each pass. The Co-DINO asset inventory covers 4,087 copied files and has SHA-256 `39d32f564bbb086e311e22c2489cd8122ce7364915c6031d0a49f04b281d5189`.

- At job start, wait up to 30 minutes for a 30-second rolling median of external CPU use ≤2 logical cores. Before each condition in each pass, apply the same check with a five-minute limit. Total waiting is capped at 45 minutes. At a limit, record the last observation and proceed with the measurement.
- Sample CPU use every two seconds. Exclude the timing process tree. For each measured pass, summarize CPU intervals with midpoints in the three 100-frame steady windows. Record median and P95. A pass qualifies at median ≤2 with observed CPU samples and no observed competing GPU compute process. Keep the previous criterion for comparison using its full attempt window and two consecutive intervals ≥1 core. The new criterion accommodates the shared host while retaining the measured load on each pass.
- Rank synchronized stage wall from the eligible passes of each condition. Pool the 300 wall samples per eligible pass. Preserve a shared-load reference result when neither pass qualifies. Also pool the CUDA-event model times from both passes and calculate a second frontier. These sum the frame forward and any learned memory calls or TRT engine calls for each input, excluding host-only lifecycle. TRT engine intervals include device transfers in the engine wrapper. CPU dispatch can still affect event intervals. Each run stores per-pass wall, events, load, warm-up, initialization and memory evidence. The two passes constitute the only scheduled repeat.

Set `graphs` and `parity` from the MeMOTR handoff, `trt_accuracy_dir` to its output directory, and `trt_accuracy_job_id` to its queue filename including `.job`. [Qualified engine](TRT16.md#memotr-full-cohort-handoff)

```bash
codino_assets="$artifacts/parent-2707-issue-2707-primary/codino-assets-from-2702"
paired_repeat=(env "PYTHONPATH=$PWD" "TENNIS_LAB_DINO_EXTENSION=$TENNIS_LAB_DINO_EXTENSION"
  "$PWD/.venv/bin/python" -B -u "$run/paired_speed.py"
  --cohort "$bench/multiview-player-evaluation-v1" --source "$bench/multiview-v1"
  --artifacts "$artifacts" --assets "$assets" --manifest "$out/speed-inputs.json"
  --codino-assets "$codino_assets" --codino-inventory "$codino_assets.SHA256SUMS"
  --temporal-python "$assets/temporal-adapter-venv/bin/python" --output "$out/paired-repeat"
  --trt16 memotr-trt16-stride1 "$graphs" "$parity"
  --quiet-repeat "$trt_accuracy_dir" "$trt_accuracy_job_id")
"${paired_repeat[@]}" --plan-only
printf -v paired_payload '%q ' "${paired_repeat[@]}"
```

### Pareto and crossing review

`pareto.py` uses common score ≥0.50 Recall@0.50, Recall@0.75 and small-person Recall@0.50. It calculates one speed frontier per metric and the joint frontier. The first suite uses median synchronized wall time for 300 steady samples. The repeat pools eligible stage-wall samples and calculates a second frontier from both rounds' CUDA events. Both use one queue job at a time. The archived continuous-control option produces a smoke result. [Pareto script](pareto.py)

```bash
.venv/bin/python -B "$run/pareto.py" --baselines "$out/codino-comparison-v1/baselines.json" \
  --paired-suite "$out/paired/suite.json" --output "$out/paired/pareto.json"

for clip in 004 028; do
  .venv/bin/python -B "$run/render_overlay.py" --cohort "$bench/multiview-player-evaluation-v1" \
    --source "$bench/multiview-v1" --artifacts "$artifacts" --clip "$clip" \
    --output "$out/overlays/$clip-cam3.mp4"
done
```

Pass a temporal `accuracy.json` with `--temporal` to include its raw common-score results in the frontier. Pass the temporal detector's `sequence` archive with `--sequence` to add raw and native-track panels to the overlay. `004/cam3` is centered at frame 282 and `028/cam3` at frame 641. The H.264 review videos preserve consecutive source frames and play at one-quarter speed. An unscored reference projection is labeled for review only. A missing archived prediction is explicitly labeled. Track IDs are colored within the camera and held/unknown rows use dashed outlines. [Downstream integration notes](TENNIS_SCENE.md)

### Full PT16 comparison

Set `production` and `queue` to the job output root and the shared training queue directory. Set `analysis` to a fresh destination. The CPU command verifies the queue snapshots and prediction streams, replays the fixed matches, and computes the bootstraps against the strongest single-frame control in each stratum and IoU. It also compares each sensitivity condition with its own standard setting. The Pareto output keeps the timing and exclusion reason for each measured condition.

```bash
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$analysis"
jq -n --slurpfile evidence "$run/pt16/pt16-evidence.json" --slurpfile timing "$run/pt16/pareto.json" \
  '$evidence[0].cases | map_values(.job_id) | .paired = $timing[0].queue.job_id' > "$analysis/jobs.json"

.venv/bin/python -B -u "$run/compare_pt16.py" --cohort "$bench/multiview-player-evaluation-v1" \
  --source "$bench/multiview-v1" --artifacts "$artifacts" --codino "$out/codino-stage1" \
  --baselines "$out/codino-comparison-v1/baselines.json" --production "$production" \
  --queue "$queue" --jobs "$analysis/jobs.json" --output "$analysis/comparison"

for clip in 004 028; do
  .venv/bin/python -B "$run/render_overlay.py" --cohort "$bench/multiview-player-evaluation-v1" \
    --source "$bench/multiview-v1" --artifacts "$artifacts" --codino "$out/codino-stage1" \
    --control codino-vit-l/pt16 --clip "$clip" --output "$analysis/overlay/$clip-cam3.mp4" \
    --sequence "$production/accuracy/taq-pt16-stride1/sequence" \
    --sequence "$production/accuracy/memotr-pt16-stride1/sequence"
done
```

The published bootstrap files contain the two score-policy objects from the original `bootstrap.json`. The published CSV uses LF line endings. [Original and published SHA-256](pt16/record.json)

### Repeat evidence reproduction

Use the PT16 and follow-up GPU output roots as `production` and `followup`. The latter includes `jobs.json` with the qualified MeMOTR accuracy job ID and the paired speed job ID, both with their `.job` suffixes, plus the GPU execution HEAD. These values and artifact hashes are recorded in the [follow-up evidence](followup/evidence.json). Set `analysis` to a new directory and use the same cohort, source, archived control and queue roots as above.

```bash
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
.venv/bin/python -B -u "$run/compare_trt16.py" --cohort "$bench/multiview-player-evaluation-v1" \
  --source "$bench/multiview-v1" --artifacts "$artifacts" --codino "$out/codino-stage1" \
  --baselines "$out/codino-comparison-v1/baselines.json" --production "$production" \
  --followup "$followup" --pt16-evidence "$run/pt16/pt16-evidence.json" \
  --queue "$queue" --output "$analysis/accuracy"

.venv/bin/python -B "$run/pareto.py" --paired-suite "$followup/paired/suite.json" \
  --baselines "$out/codino-comparison-v1/baselines.json" \
  --temporal "$production/accuracy/taq-pt16-stride1/accuracy.json" \
  --temporal "$production/accuracy/memotr-pt16-stride1/accuracy.json" \
  --temporal "$followup/accuracy/memotr-trt16-stride1/accuracy.json" \
  --output "$analysis/pareto-repeat.json"
.venv/bin/python -B "$run/speed_repeat_report.py" --repeat "$analysis/pareto-repeat.json" \
  --previous "$run/pt16/pareto.json" --output "$analysis/timing"

for clip in 004 028; do
  .venv/bin/python -B "$run/render_overlay.py" --cohort "$bench/multiview-player-evaluation-v1" \
    --source "$bench/multiview-v1" --artifacts "$artifacts" --codino "$out/codino-stage1" \
    --control codino-vit-l/pt16 --clip "$clip" --output "$analysis/overlay/$clip-cam3.mp4" \
    --sequence "$production/accuracy/taq-pt16-stride1/sequence" \
    --sequence "$production/accuracy/memotr-pt16-stride1/sequence" \
    --sequence "$followup/accuracy/memotr-trt16-stride1/sequence"
done
```

### Archived standard tracking comparison

Set `archive` to the original `i2363-all-v1` output root. The scorer reads the detections and tracks before court-player selection from `inputs/dataset`. It verifies the artifact IDs against the checked-in CSV, checks the media bytes and source frame axes, and verifies the original detection score and box for each observation. GSI interpolations are excluded. The shared temporal scorer uses the fixed quality mask and reports the saved DINO threshold and the post-tracking score ≥0.50 condition. The archive's AFLink IDs use offline linking. [Original #2363 output location](../run-i2363-trt-player-video/README.md#保存先と可視化)

The CSV is the 96-row subset of `knowledge/runs/run-meiji-doubles-player-reconstruction/cpu-upstream.csv` at `61fef16091952b5c0df06f89b32603656a29a745`. The original blob's SHA-256 is `210b689f9df7c6a1e2c133482bfc17410fd6ef68674e512962a633ef1d931113`. Keep rows for each `(clip_id, camera_id)` in the pinned evaluation manifest and the four nodes `person_detection`, `person_pose_features`, `person_appearance_features`, and `person_tracking`. Preserve the original header and row order, writing LF line endings. The subset's SHA-256 is `aff34f8ef5c3217b5122ef1d8f7feb1c6ffed61340e130247d6f871eb30f8ad5`. The repro needs the archived data and the PR checkout. [Fixed artifact IDs](followup/standard-track-upstream.csv)

```bash
env PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B "$run/score_standard_tracks.py" \
  --cohort "$bench/multiview-player-evaluation-v1" --archive "$archive" \
  --pins "$run/followup/standard-track-upstream.csv" \
  --output "$analysis/standard-track-identity.json"
cmp "$analysis/standard-track-identity.json" "$run/followup/standard-track-identity.json"
```

The CPU replay scored 6,844 images from 24 independent camera streams. The evidence file has SHA-256 `eafb08e32c28b0855c81deb794751ebe649ea1d834156f87618caa283c4bdae0`. [Archived tracking comparison](RESULTS.md#標準経路とのカメラ内id比較) · [Inputs and results](followup/standard-track-identity.json)

## Sequential conditions

Each condition runs in a fresh process. The three TAQ-MOTR and four MeMOTR PT16 conditions use pinned model settings, with only the listed overrides. TRT16 requires a successful PT16/TRT16 comparison for the exact engine plan, graph and parity source hashes. ARUDet and MotionDETR have no available official person-detection assets in the assets investigation. [Model assets and terms](ASSETS.md) · [TRT16 build and parity](TRT16.md)

| Condition | Source stride | History setting |
| --- | ---: | --- |
| `taq-pt16-stride1` | 1 | Official `qpn_interact_max_state=1` |
| `taq-pt16-stride2` | 2 | Official `qpn_interact_max_state=1` |
| `taq-pt16-qpn-minus1` | 1 | `qpn_interact_max_state=-1` |
| `memotr-pt16-stride1` | 1 | Official `long_memory_lambda=0.01` |
| `memotr-pt16-stride2` | 2 | Official `long_memory_lambda=0.01` |
| `memotr-pt16-memory-0` | 1 | `long_memory_lambda=0` |
| `memotr-pt16-memory-0.04` | 1 | `long_memory_lambda=0.04` |
| `taq-trt16-stride1` | 1 | TRT16 parity 不合格（2回の修正後も IoU P05 0.975） |
| `memotr-trt16-stride1` | 1 | Fixed FP32 transformer, 61-frame parity passed at IoU P05 0.988826 |
| ARUDet PT16/TRT16 | — | 公開資産なし・未実測 |
| MotionDETR PT16/TRT16 | — | 公開資産なし・未実測 |

`run_sequence.py accuracy` resets once per clip and camera, checks the display order and flushes outputs before resetting. It publishes `sequence/` atomically. The two canonical prediction files contain the 6,844 scoring images and the sidecar preserves both row streams throughout the input sequence. The score command checks the hashes and replays the sidecar against the ordered canonical rows before matching.

`accuracy.json` includes the existing spatial scorer and temporal diagnostics for all valid decoder queries, current-decoder native tracks and the detection-query diagnostic. The official decoder score uses the inclusive native birth cutoff for both types of query, 0.80 for TAQ-MOTR and 0.50 for MeMOTR. Official tracks retain the native lifecycle, active state and result filters recorded by each adapter. The common condition applies inclusive score ≥0.50 to the archived rows of each stream. Only `origin=0` track rows enter BBox matching and ID diagnostics. The report counts held, predicted and unknown rows separately and the sidecar retains every native track. ID switch, fragmentation and consistency use the observed matches and their corresponding intervals. [Scoring definitions](../../../src/tennis_scene/evaluation/player_pose/README.md)

### Queue payloads

Use the corresponding asset environment from [ASSETS.md](ASSETS.md) and the verified `TENNIS_LAB_DINO_EXTENSION` for PT16. Run the payloads from the worktree with absolute paths. Submit each accuracy payload to the shared queue as a `half` job for issue 2707. For MeMOTR TRT16, append the qualified graph directory and parity receipt to the accuracy launcher and pass the same paths with flags to the separate speed payload. Set `assets` to the absolute directory holding the pinned checkouts and checkpoints and `condition` to an eligible condition name. Each invocation uses its own output directory.

```bash
run="$PWD/knowledge/runs/run-meiji-temporal-detr-detection"
python="$assets/temporal-adapter-venv/bin/python"
runtime=(env "PYTHONPATH=$PWD:$run" OMP_NUM_THREADS=4 MKL_NUM_THREADS=2
  OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1)
if [[ "$condition" == *-pt16-* ]]; then
  runtime+=("TENNIS_LAB_DINO_EXTENSION=${TENNIS_LAB_DINO_EXTENSION:?}")
fi
gpu_inputs=(--source "$bench/multiview-v1" --assets "$assets")

backend_inputs=()
accuracy_assets=()
if [[ "$condition" == memotr-trt16-stride1 ]]; then
  backend_inputs=(--graphs "$graphs" --parity "$parity")
  accuracy_assets=("$graphs" "$parity")
fi
head="$(git rev-parse HEAD)"
accuracy_job=("${runtime[@]}"
  bash "$run/queue_accuracy.sh" "$condition" "$assets" "$bench" "$out/accuracy/$condition" "$head"
  "${accuracy_assets[@]}")
speed_job=("${runtime[@]}" "$python" -B -u "$run/temporal_speed.py"
  --cohort "$bench/multiview-player-evaluation-v1" --output "$out/speed/$condition"
  --condition "$condition" --manifest "$out/speed-inputs.json"
  "${gpu_inputs[@]}" "${backend_inputs[@]}")
# Render the selected array as one shell command for the shared queue.
printf -v accuracy_payload '%q ' "${accuracy_job[@]}"
printf -v speed_payload '%q ' "${speed_job[@]}"
```

For the full cohort, retry from a fresh output directory if inference failed before the archive was published. If scoring alone needs to be repeated, use `run_sequence.py --cohort "$bench/multiview-player-evaluation-v1" --output "$out/accuracy/$condition" score` with the CPU environment. The speed command accepts stride 1, including the history perturbations. The stride 2 sensitivity conditions reuse the same source windows for accuracy and consume the planned scoring grid. The 300-sample speed comparison uses the common stride 1 inputs.

Reuse `speed-manifest.json` from the single-frame suite as `$out/speed-inputs.json`, or reproduce it with the CPU `speed.py manifest` command. Stateful speed times end with a device synchronization and include host tracking and lifecycle, transfers, and validation of adapter outputs. The first step of each block follows a reset. Report total wall time for each short window with predecoded input and the long window with streaming decode. The three prefix periods account for 90 of the 390 short steps. The long series records sampled NVML usage and Torch allocator peaks, including memory change from frame count 30 to count 1,288. The CUDA intervals time the PT frame and memory entry points or the TRT engines. TensorRT input transfers inside the engine wrapper are part of its event intervals. Use synchronized step wall for the primary speed comparison.

### Resource estimates

PT16 projections multiply the mean and P95 of the synchronized steps after the first frame by the remaining input count and add the observed model load and first step once per condition. Predictions and sidecar sizes use bytes per scoring image and input frame from the complete 369-frame GPU smoke archive. I/O, CPU scoring and telemetry add wall time. State allocations and row counts can vary by camera, clip and history setting. Stride 2 still decodes intervening display frames. [Measured inputs and exact projections](gpu-qualification-results.json)

| Condition(s) | Projected accuracy time (min) | Projected temporal speed time (min) | NVML increase observed in PT16 smoke (GiB) | Projected predictions and sidecar (MiB) |
| --- | ---: | ---: | ---: | ---: |
| TAQ-MOTR PT16 stride 1, standard or HQG perturbation | 26.8–35.6 each | 3.7–4.7 each | 0.79 | 413 each |
| TAQ-MOTR PT16 stride 2 | 13.6–18.0 | — | 0.79 | 274 |
| MeMOTR PT16 stride 1, standard or either memory perturbation | 26.6–32.6 each | 3.5–4.3 each | 0.88 | 503 each |
| MeMOTR PT16 stride 2 | 13.5–16.5 | — | 0.88 | 334 |

The seven planned PT16 accuracy runs project to about 2.7–3.4 hours of load and adapter work and about 2.87 GiB for predictions and sidecars. The measured VRAM figures are sampled device-wide increases on one camera series. The checkpoints occupy 188 MiB for TAQ-MOTR and 576 MiB for MeMOTR, shared across conditions. A speed receipt needs under 1 MiB of local output and short predecoding uses about 2.26 GiB of host image storage. MeMOTR TRT16 qualification observed a 548 MiB capture peak delta. Its two existing plans need about 156 MiB, and the PT16 archive suggests about 0.5 GiB of prediction output for the same cohort. The full-cohort TRT16 run retains the six-GiB host memory limit. [TRT16 timings and plan sizes](TRT16.md#precision-only-trial-2)

Allocate an estimated upper bound of 6 GiB of host RAM per PT16 accuracy job. This covers the observed checkpoint sizes, per-frame numeric rows and JSON archive cache, plus headroom for the CPU model, decoder, scoring and native libraries. Two `half` jobs can consume up to 12 GiB together. The launch host reported 39.2 GiB total and about 27 GiB available during preflight. The queue payload enforces 6 GiB per job via a systemd user scope within the owned process group and records peak process RSS and wall time in `host-usage.txt`. Reserve separate `half` jobs for the seven conditions and enqueue the two standard stride 1 conditions first. [PT16 queue payload](queue_accuracy.sh)
