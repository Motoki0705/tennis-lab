# Temporal DETR ONNX and TensorRT preparation

The export specializes batch 1 and the model's preprocessed H/W. TAQ uses `768×1344`. MeMOTR uses `800×1422` and pads the width to `1440` inside the graph, with the same 18 masked columns as the official input path. Input tensors are preprocessed RGB and output box tensors before the host are normalized `cxcywh`. The adapter restores original-pixel `xyxy` and emits the existing sequence contract.

| Model | Graph and state boundary |
| --- | --- |
| TAQ-MOTR Mix | `frame` updates query/ref/long-memory/last-output tensors, uses the updated state in HQG and decoder, and returns the updated tensors, logits, boxes, mask, queries and reference points. The host applies official ID assignment, recovery, Hungarian matching, and lifecycle. |
| MeMOTR | `frame` consumes the carried query, reference and mask and returns decoder rows and embeddings. Native `RuntimeTracker` and active-track selection provide the input to `memory`, which returns the updated query/ref/long-memory/last-output tensors. The host retains native result filters. |

The default capacity is 32 track slots. Fixed capacity and a boolean key mask preserve the compact official order, allow an empty first frame, and let the same ONNX graph serve every supported count. The memory updater preserves non-refreshing valid tracks in attention and prevents an all-masked row on empty state. ONNX receives fixed-shape tensors even when the native host has zero tracks. The other approach, a dynamic track axis, would require separate handling for zero-length tensors and refactoring TAQ's data-dependent HQG compaction and attention shape. That is a larger change to prove across optimization profiles. Overflow raises before packing that state. A larger capacity requires a new export and parity run.

`grid-fp32` calls the pinned bilinear sampling reference and exports standard `GridSample` nodes for ORT CPU. `grid-fp16` and `plugin-fp16` use the same FP32 export followed by typed FP16 lowering of the image/decoder Conv, Gemm and MatMul nodes. The host ABI, MSDA sampling, and learned track memory updates keep FP32. The typed plugin path uses `MultiscaleDeformableAttnPlugin_TRT` v2 with INT32 spatial shapes and level starts. The export computes both tensors as constants from the fixed feature shapes. This avoids the legacy exporter's shape error on MeMOTR's cumulative level offsets. [NVIDIA TensorRT 10.14 plugin source](https://raw.githubusercontent.com/NVIDIA/TensorRT/release/10.14/plugin/multiscaleDeformableAttnPlugin/multiscaleDeformableAttnPlugin.cpp)

## CPU export and parity

Use an existing dedicated run environment as in [ASSETS.md](ASSETS.md). The local checked dependencies include ONNX 1.21.0 and ONNX Runtime 1.30.0. The verifier explicitly selects `CPUExecutionProvider`. Run the following from the worktree root for each `model_id` in `taq-motr-mix`, `memotr`. Write ONNX, NPZ, hashes and receipts only to private worktree outputs.

```bash
run_dir="$(realpath knowledge/runs/run-meiji-temporal-detr-detection)"
assets="$(realpath outputs/asset-audit)"
python="$assets/temporal-adapter-venv/bin/python"
media="$PWD/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v1/videos/video_000/clips/clip_003/media/cam0.mp4"
graph_root="${TEMPORAL_ONNX_ROOT:-$assets/onnx-repro}"
out="$assets/onnx-repro-parity/$model_id"
export PYTHONPATH="$PWD:$run_dir"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$python" -B "$run_dir/export_temporal_onnx.py" --assets "$assets" --out "$graph_root" \
  --model "$model_id" --variant grid-fp32 plugin-fp16 grid-fp16
common=(--assets "$assets" --media "$media" --model "$model_id" --start 0 --count 6)
"$python" -B "$run_dir/verify_temporal_onnx.py" capture "${common[@]}" \
  --backend pt32 --out "$out/pt32.npz"
"$python" -B "$run_dir/verify_temporal_onnx.py" capture "${common[@]}" \
  --backend ort32 --graphs "$graph_root/$model_id/grid-fp32" \
  --out "$out/ort32.npz" --repeat
"$python" -B "$run_dir/verify_temporal_onnx.py" compare --reference "$out/pt32.npz" \
  --candidate "$out/ort32.npz" --receipt "$out/parity.json"
```

For a delegated worker, put the payload in a shell script in worktree outputs and launch it through `tl parent-local-jobs start`. Frame indexes are source indexes. A window with a different start still resets at its first frame. Supply the matching media hash and series keys for other media.

The receipt includes shape, dtype and max/P95 absolute differences for the same slot order of all valid raw rows, native track rows, query/ref/memory tensors, output embeddings and discrete state per frame. It requires finite values and exact reset replay of the candidate. Raw detection parity uses score `≥0.50`; native track parity uses the complete officially filtered output. Both use the shared IoU P05 `≥0.98`, score error P95 `≤0.01`, and separate missing/extra fractions `≤0.01`. The CPU comparison also checks floating track state with `atol=0.002`, `rtol=0.005` and records low-score raw outliers for inspection. TRT16 retains the shared output thresholds, exact native IDs and discrete state, the observed float-state differences, and the SHA-256 of each engine plan. The full-cohort runner requires a passing PT16/TRT16 receipt from at least six frames with matching source, graph and plan hashes. [Shared detection parity rules](../../../src/utils/inference_parity.py)

The CPU run on cam0 frames 0–5 passed the shared thresholds for both models and reproduced the full candidate trace after reset. TAQ had a raw order swap at frame 1 between slots 170 and 171, both with scores around 0.014. The maximum absolute coordinate difference in the original slot order was 150.3301 px. Matching those two slots to each other gave a maximum difference of 0.00110 px. The native track IDs and all admitted detections matched. This window covers empty input state and populated track state.

## GPU qualification

Run one PT16 job and one TRT16 job per model. The PT16 job uses the full 369-frame stride 1 series from `003/cam0`, archives both streams and reopens them before scoring the 185 scoring images. The qualification receipt records synchronized adapter time, reset, model load, the first step, total series time and sampled memory. The frame timings include the native lifecycle and exclude video decode. NVML is device-wide, so another half-slot workload can contribute to its sampled delta. Torch allocator peaks are process-local.

The PT16 job also compares frames 0–11 from a clean reset on CUDA FP32 and PT16. It reports differences for decoder rows with score ≥0.50, the official native tracks and the observed state. This measures numerical precision sensitivity. TRT16 uses the prepared `plugin-fp16` export and requires the matching model's completed PT16 stage. The build receipt records per-graph time, size and plan SHA-256, and device-wide NVML memory throughout the build. TensorRT 10.14.1.48.post1 registers `MultiscaleDeformableAttnPlugin_TRT` v2 on this runtime. The first attempt uses a 1 GiB tactic workspace, as in the RT-DETRv4 reference build. [RT-DETRv4 settings](../run-meiji-player-model-comparison/rtdetrv4.md)

Both engines run `004/cam3` frames 250–310 with a reset at frame 250, covering the reference crossing at frames 272–298, including the #2636 review frame 282. The candidate repeats the same inputs after reset. A failed comparison keeps its output and state differences. Use a fresh output root for a separately recorded build attempt. [Crossing review](https://github.com/Motoki0705/tennis-lab/issues/2636)

From the clean worktree, set `assets` to the authorized local asset directory with `onnx-ready` and `temporal-adapter-venv`. Set `TENNIS_LAB_DINO_EXTENSION` to the verified absolute binary path. Use the shared queue path and the current Codex session ID.

```bash
run="$PWD/knowledge/runs/run-meiji-temporal-detr-detection"
bench="$PWD/data/tennis_multiview/processed/meiji_4cam/benchmarks"
queue="$PWD/.agents/skills/training-queue/scripts/training_queue.sh"
head="$(git rev-parse HEAD)"
out="$PWD/outputs/meiji-temporal-detr-detection/gpu-qualification-$head"
: "${TRAINING_QUEUE_DIR:?Set the parent-verified shared queue path}"
: "${CODEX_SESSION_ID:?Set the active Codex session ID}"
: "${TENNIS_LAB_DINO_EXTENSION:?Set the verified CUDA extension path}"
export TRAINING_QUEUE_DIR
bash "$queue" status
for model_id in taq-motr-mix memotr; do
  for stage in pt16 trt16; do
    resource=half
    duration=3m
    if [[ "$stage" = trt16 ]]; then
      resource=all
      duration=26m
    fi
    printf -v payload '%q ' timeout --signal=TERM --kill-after=15s "$duration" \
      env "TENNIS_LAB_DINO_EXTENSION=$TENNIS_LAB_DINO_EXTENSION" \
      bash "$run/queue_qualification.sh" "$stage" "$model_id" "$assets" "$bench" "$out" "$head" 1024
    bash "$queue" add "$payload" --name "i2707-$model_id-$stage-smoke" \
      --provider codex --session "$CODEX_SESSION_ID" --issue 2707 --resource "$resource" \
      --idempotency-key "i2707/$head/$model_id/$stage/attempt-1"
  done
done
```

The job timeouts total 58 minutes before shutdown grace. The queue reserves an exclusive slot for each model's TensorRT build and parity attempt.

## Qualification results

The four jobs ran on 2026-12-02 JST at `e2e549e6bbfd7f403c8c5add01c41bad944ba162` with RTX 5060 Ti, driver 621.24, Torch 2.13.0+cu130, OpenCV 5.0.0 and TensorRT 10.14.1.48.post1. The evidence index records job IDs, artifact locations and SHA-256 values for the logs, receipts, predictions, traces, exports and engine plans. [Evidence index](gpu-qualification-results.json)

### PT16

Both PT16 jobs completed with finite decoder and native track rows. Reopening both streams and scoring against the frozen 185 images reproduced the saved score receipts. The subset contains 740 eligible player boxes. The smoke Recall at IoU 0.50 / 0.75 uses decoder scores ≥0.50. [Score and timing receipts](gpu-qualification-results.json)

| Model | Load / first step (s) | Synchronized step P50 / P95 (ms) | NVML peak increase / torch peak reserved (MiB) | Smoke Recall@0.50 / @0.75 (%) |
| --- | ---: | ---: | ---: | ---: |
| TAQ-MOTR Mix | 6.03 / 18.51 | 109.67 / 155.99 | 810.64 / 758 | 98.11 / 32.30 |
| MeMOTR | 7.79 / 9.43 | 112.04 / 143.27 | 904.64 / 852 | 22.30 / 9.05 |

On frames 0–11, the CUDA FP32 reference and PT16 each met the shared thresholds. The observed native ID arrays agreed at every frame. The raw and native track comparisons each had zero missing or extra boxes. [Precision receipts](gpu-qualification-results.json)

| Model and output | Matched boxes | IoU P05 | Coordinate absolute error P95 (px) | Score absolute error P95 |
| --- | ---: | ---: | ---: | ---: |
| TAQ-MOTR raw score ≥0.50 | 111 | 0.998857 | 0.0235 | 0.000582 |
| TAQ-MOTR native tracks | 108 | 0.998959 | 0.0237 | 0.000536 |
| MeMOTR raw score ≥0.50 | 12 | 0.994368 | 0.1556 | 0.000191 |
| MeMOTR native tracks | 12 | 0.994368 | 0.1556 | 0.000191 |

### TRT16

All three `plugin-fp16` engines built with the 1 GiB tactic workspace. The build receipts verified the plans against the fixed ONNX exports. The wall measurements include the full build command's measured stages, with separate rows for the MeMOTR frame and memory plans. [Build receipts and full plan SHA-256 values](gpu-qualification-results.json)

| Model | Build wall (s) | NVML peak increase during build (MiB) | Plan size (MiB) | Crossing-window result |
| --- | ---: | ---: | ---: | --- |
| TAQ-MOTR Mix | 654.72 | 720.64 | 129.12 | A valid decoder query produced a nonfinite logit. The capture stopped before producing a TRT16 comparison or reset replay. |
| MeMOTR | 357.05 | 956.93 | 124.43 | The finite 61-frame capture replayed exactly after reset. Native IDs agreed. Both streams failed the BBox and score thresholds. |

The TAQ failure receipt identifies the decoder output check. The source frame and the distinction between NaN and infinity were not captured. Its 61-frame PT16 reference was finite. MeMOTR matched 60 boxes per stream with zero missing or extra boxes. Across the window, both streams had IoU P05 0.949135 and score absolute error P95 0.021995 against limits of 0.98 and 0.01. Coordinate absolute error P95 was 1.1748 px. The score error P95 was 0.001879 during the crossing and 0.039798 in frames 299–310. The long-memory absolute difference had P95 0.05756 and maximum 0.45626 in the recorded slot order. [Failure receipt and interval distributions](gpu-qualification-results.json)

The full-cohort gate requires a passing engine-specific parity receipt. The original TRT16 plans stopped at qualification. The final trial and the qualified MeMOTR plans are documented below.

## TensorRT discrepancy investigation

The diagnostic run replays the original, SHA-256-verified qualification plans on `004/cam3` frames 250–310. It records the first frame with a nonfinite valid logit and counts NaN, positive infinity and negative infinity separately. It saves identical frame and carried state inputs for comparison at the empty state, at crossing frame 282 if reached, and at either the TAQ failure or MeMOTR frame 308. Frame 308 had the largest absolute native score difference in the existing MeMOTR trace. The replay streams the video one frame at a time.

The diagnostic frame plan exposes normalization and MSDA outputs. TAQ also exposes the decoder and query generator MatMul outputs. The taps preserve the ONNX operations and types, and the receipt compares the original and instrumented plan's final outputs on the same inputs to detect changes caused by different tactics. PyTorch FP32 and AMP FP16 run the same padded learned graph inputs with FP32 native MSDA and memory updates. The diagnostics count nonfinite values over the full selected tensors and report the absolute error and relative L2 from deterministic, evenly spaced samples. The added outputs can change tactic selection, so a layer diagnosis requires reproducing the discrepancy at the original outputs.

Run one `all` queue job per model through [queue_trt_diagnosis.sh](queue_trt_diagnosis.sh). Pass the model ID, the absolute asset directory, the primary worktree, the `multiview-v1` data root, the private output root, and the exact diagnostic commit. Supply the verified native DINO MSDA binary in `TENNIS_LAB_DINO_EXTENSION`. The diagnostic rebuild changes no operator precision. Any subsequent precision-only correction is evaluated with the same crossing window and full engine-specific qualification gate.

### Diagnosis from the original and instrumented plans

The diagnostic jobs ran at `80d1fbf9746371f60ddb505d596d5797a22d0849`. Receipts are under `outputs/temporal-trt-diagnosis-80d1fbf9746371f60ddb505d596d5797a22d0849/<model>/`.

- **TAQ-MOTR Mix.** The original plan produced NaN for all 200 valid logits at source frame 250, the reset frame. Both infinity counts were zero. All 51,200 detection-query values leaving decoder layer 0 were already NaN. The 32 padded track slots still held zero at that layer. PyTorch FP32 and PT16 were finite. The instrumented plan was finite at all 140 taps and changed the original plan's final outputs. The earliest observed boundary in the original plan is decoder layer 0. The change after tapping makes tactics or fusion a plausible contributor and leaves the exact first operator unresolved.
- **MeMOTR.** The original plan was finite throughout the 61 frames. On the same graph inputs at frame 308, the first tapped encoder MSDA output differed from PyTorch PT16 by 0.009919 absolute P95 and 0.05306 relative L2. PT32 versus PT16 on that output gave 0.002176 absolute P95 and 0.002060 relative L2. Similar differences were already present at 250 and 282. At frame 308 the instrumented and original plans differed by 0.015625 logit P95, and the original plan versus padded PyTorch PT16 differed by 0.095508 logit P95. The typed ONNX has FP16 round trips between FP32 steps in the pre-sampling input branches of all six encoder MSDA layers, including the final location add and attention softmax. The sampler consumes FP32 after those round trips. They are a precision-loss candidate within the first measured divergence, with upstream contributions still possible.

| Diagnostic plan | Build wall (s) | Device-wide NVML peak delta (MiB) | Plan SHA-256 |
| --- | ---: | ---: | --- |
| TAQ-MOTR Mix | 596.05 | 823.58 | `8ff5b63ab18f8ab26000211395f343670e033223f43232fb636048af54935446` |
| MeMOTR frame | 344.61 | 974.64 | `e9fda340f6589c68c5220674b729ef29fdc7267a9a233827a9566dd17f7ecb47` |

### Precision-only trial 1

Both candidates keep the pinned MSDA v2 plugin, learned state update, input capacity, TensorRT builder and host lifecycle. The export records each changed Conv, Gemm or MatMul name and the number of avoided FP16 round trips per region in `fp32_trial`. The build receipt carries the same list. Only converter-added downcast/upcast pairs on edges within a selected region are bypassed. Edges across the selected region's boundary retain the baseline conversion.

| Model | Regions fixed at FP32 in trial 1 | Reason |
| --- | --- | --- |
| TAQ-MOTR Mix | `/decoder/decoder/layers.0/` including self-attention, cross-attention projections, and FFN | First invalid detection-query outputs appear at this layer in the original plan. |
| MeMOTR | `/model/transformer/encoder/layers.0/self_attn/` through `/model/transformer/encoder/layers.5/self_attn/` including value, offset, attention-weight and output projections and their intermediate edges | The discrepancy is already present at the first encoder sampler, and the same precision boundaries recur in all six encoder samplers. |

[queue_trt_precision.sh](queue_trt_precision.sh) takes the trial number, model, assets, media root, output root, clean HEAD and the explicit list of ONNX region prefixes. It builds with the original 1 GiB workspace and runs both backends on source frames 250–310, with an exact repeat after reset for TRT16. It writes the resulting build, trace, and shared parity receipts. The trial keeps the qualification thresholds and leaves a distinct output directory per model and attempt.

Both trial 1 plans built at `7ce74a6be8007facec99932fdc2d193d673810fd`. The job outputs are under `outputs/temporal-trt-precision-7ce74a6be8007facec99932fdc2d193d673810fd/attempt-1/<model>/`. The frame exports promoted 12 TAQ operators and 24 MeMOTR operators and bypassed 106 and 134 internal cast pairs respectively.

| Model | Build wall (s) | Device-wide NVML peak delta during build (MiB) | Frame plan SHA-256 | Qualification |
| --- | ---: | ---: | --- | --- |
| TAQ-MOTR Mix | 774.50 | 816.64 | `e713f341c92957a9e61dcf481e749c668f46a97d2ec0616dd5f5426e13a28955` | Nonfinite valid decoder logits at source frame 250. The PT16 reference completed all 61 frames. |
| MeMOTR | 588.21 | 965.07 | `6c688573646d1a0409fbea5affce92725a141a7995b275b91e50a52883649d22` | Finite on all 61 frames with exact reset replay and native IDs. Both comparison streams had IoU P05 0.954676, absolute score error P95 0.029488, and coordinate error P95 1.1748 px. The IoU and score gates failed. |

The MeMOTR memory plan SHA-256 is `f40aa02f5077ea59b82b8cca136ae1f529241d2e0b980553de09127b441b96c2`. Each MeMOTR stream matched 60 boxes with zero missing or extra. The long-memory absolute difference had P95 0.06295 and maximum 0.72974 in native slot order.

### Precision-only trial 2

Trial 1 retained FP16 round trips on edges entering the promoted regions. In TAQ, the first decoder layer still consumes reference coordinates through a downcast and upcast at the parent decoder's `Slice_5` output. The parent also produces the HQG detection seeds. In MeMOTR, the first encoder sampler receives the reference grid through a downcast and upcast at encoder `Mul_16`, even though the projection and location add inside attention run in FP32. The later decoder attention outputs also had measurable divergence in the diagnostic trace.

| Model | Trial 2 FP32 region | Covered boundary |
| --- | --- | --- |
| TAQ-MOTR Mix | `/decoder/` | HQG, reference and mask preparation, and all decoder layers and heads. This keeps the detection seeds and reference updates in the same FP32 region as decoder layer 0. Backbone and image encoder retain mixed precision. |
| MeMOTR | `/model/transformer/` | Valid ratios and encoder reference grid, encoder and decoder attention, and iterative reference refinement. The backbone, input projections, and prediction heads retain mixed precision. |

The second trial uses the same plugin, capacity and crossing qualification. If valid decoder logits are nonfinite, the job replays that same failed plan to record the source frame and the NaN and infinity counts. Trial 2 is the final repair attempt per model.

Both trial 2 builds ran on 2026-12-02 JST at `bf6e2cde2127e7705f554ff2a392d40577f9dbf9`. The frame export promoted 167 TAQ operators and 148 MeMOTR operators. It bypassed 1,397 and 1,462 internal FP16 round trips respectively. The exact node names and region counts are in `build.json` and `export-receipt.json` under each model's `outputs/temporal-trt-precision-bf6e2cde2127e7705f554ff2a392d40577f9dbf9/attempt-2/<model>/` artifacts.

| Model | Build wall (s) | Device-wide NVML peak delta during build / TRT16 capture (MiB) | Frame plan SHA-256 | Memory plan SHA-256 |
| --- | ---: | ---: | --- | --- |
| TAQ-MOTR Mix | 753.49 | 802 / 524 | `051328f161aed9230fd1b515308308875184d25c3e4db9abb282957e9385f99b` | N/A |
| MeMOTR | 359.13 | 864 / 548 | `41a8fe71cb0c7a1023e2c827e874d9a88b6385c57e2d14dc7e985f52e8a3825e` | `f2db79589902eca05296c22bf508cf37f8e33c79cb24e850066977fe1a537d02` |

Both candidates captured all 61 frames of `004/cam3` (250–310, stride 1, 60000/1001 fps). Tensor shapes, dtypes, discrete state and native track IDs matched the PT16 reference. Both captures stayed finite and replayed exactly after reset. The shared detection rules use IoU P05 ≥0.98, absolute score error P95 ≤0.01 and separate missing and extra fractions ≤0.01. The receipt's `reference.backend` records the PT16 reference used here. The nested shared criteria carry the generic PT32 label.

| Model and output | Matched boxes | IoU P05 | Absolute score error P95 | Absolute coordinate error P95 (px) | Qualification |
| --- | ---: | ---: | ---: | ---: | --- |
| TAQ-MOTR Mix raw score ≥0.50 | 246 | 0.975206 | 0.002585 | 0.4332 | Failed IoU |
| TAQ-MOTR Mix native tracks | 244 | 0.975198 | 0.002585 | 0.4330 | Failed IoU |
| MeMOTR raw score ≥0.50 | 60 | 0.988826 | 0.001613 | 0.2637 | Passed |
| MeMOTR native tracks | 60 | 0.988826 | 0.001613 | 0.2637 | Passed |

All four comparisons had zero missing and zero extra boxes. During the crossing (272–298), native-track IoU P05 was 0.974781 for TAQ and 0.988821 for MeMOTR. TAQ's IoU P05 also stayed below 0.98 in each of the two flanking intervals. In native slot order, the long-memory absolute error P95 / max was 0.71485 / 2.37527 for TAQ and 0.00981 / 0.08334 for MeMOTR. Across all raw query rows in slot order, including scores below 0.50, coordinate error P95 was 1,094.04 px for TAQ and 1.58 px for MeMOTR. The shared IoU comparison matches eligible boxes by geometry. For TRT16, the floating state statistics are diagnostic.

With the wider TAQ decoder FP32 region, the candidate stayed finite throughout this window. The exact operator that first produced NaNs remains unresolved because exposing intermediate outputs changed the original plan's result, and trial 2 promoted multiple operators together. TAQ exhausted both precision trials and remains unqualified for full-cohort execution. With the wider MeMOTR transformer FP32 region, both output streams met the shared detection thresholds and the long-memory difference decreased.

| Model | Queue job ID | Queue log SHA-256 | `parity.json` SHA-256 |
| --- | --- | --- | --- |
| TAQ-MOTR Mix | `0-8203804702936148826_2026-12-02T07-08-17-063851173Z_170498_i2707-trt-taq-motr-mix-fp32-trial2.job` | `be241fe747e8bb65cc894566514daa0f6a62e6e2aae42093cecee5c7b0af8f79` | `f4487bbd76bc1f5287002aa7f8ba5677fce528879c159293e93165ff8a4dc928` |
| MeMOTR | `0-8203804702342456112_2026-12-02T07-08-17-657543887Z_170600_i2707-trt-memotr-fp32-trial2.job` | `5981cd0e03cab9097b790eb4b6e4afd78835b4cc663874e90107b3d9e404b3ae` | `84fcfd54a6a96907f0f296145c18471be5dfce9e621821c84d851601a44c39cd` |

### MeMOTR full-cohort handoff

Use the original trial 2 MeMOTR frame and memory plans with `memotr-trt16-stride1` (batch 1, 800×1422, capacity 32, `LONG_MEMORY_LAMBDA=0.01`, `plugin-fp16` with FP32 transformer and memory update). Recomputing the receipt from the saved traces reproduced it byte for byte. The runner's parity gate accepted the source, graph and plan hashes for MeMOTR and rejected the TAQ candidate. Integrate the sources pinned by the trial 2 receipt before submitting the full-cohort job. The runner compares those files by content.

Run the accuracy payload through the shared GPU queue from the integrated worktree. Set `output` to a new absolute result directory.

```bash
checkout="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
run="$PWD/knowledge/runs/run-meiji-temporal-detr-detection"
bench="$PWD/data/tennis_multiview/processed/meiji_4cam/benchmarks"
worker_outputs="$checkout/.worktree-outputs/parent-2707-issue-2707-assets"
assets="$worker_outputs/asset-audit"
trial="$worker_outputs/temporal-trt-precision-bf6e2cde2127e7705f554ff2a392d40577f9dbf9/attempt-2/memotr"
graphs="$trial/export/memotr/plugin-fp16"
parity="$trial/parity.json"

PYTHONPATH="$PWD:$run" "$assets/temporal-adapter-venv/bin/python" -B -u "$run/run_sequence.py" \
  --cohort "$bench/multiview-player-evaluation-v1" --output "$output" accuracy \
  --source "$bench/multiview-v1" --assets "$assets" \
  --condition memotr-trt16-stride1 --graphs "$graphs" --parity "$parity"
```

Use the same two paths for `paired_speed.py --trt16 memotr-trt16-stride1 "$graphs" "$parity"`. The full-cohort run completed and the speed repeat used those same plans. [Full-cohort scores and paired timing](RESULTS.md) · [Matched plan and queue receipts](followup/evidence.json)
