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

The CPU run on cam0 frames 0–5 passed the shared thresholds for both models and reproduced the full candidate trace after reset. TAQ had a raw order swap at frame 1 between slots 170 and 171, both with scores around 0.014. The maximum absolute coordinate difference in the original slot order was 150.3301 px. Matching those two slots to each other gave a maximum difference of 0.00110 px. The native track IDs and all admitted detections matched. This window covers empty input state and populated track state. A real crossing interval remains to be checked.

## GPU queue payload

After weight use is approved, run the PT16 reference first and use the same checkout and pinned inputs for TRT16. Use a known shared queue directory and the active Codex session ID. Set `TENNIS_LAB_DINO_EXTENSION` to the pinned absolute DINO extension. Set `TRT_WORKSPACE_MIB` to the workspace limit agreed for the build. The prepared TensorRT API path uses strongly typed plans, verifies graph and plan hashes and records the device and TensorRT version in the engine manifest. An installed TensorRT 10.14 build with the v2 plugin registered is needed for `plugin-fp16`. The parser and engine execution remain GPU verification steps.

```bash
repo="$(git rev-parse --show-toplevel)"
cd "$repo"
run_dir="$repo/knowledge/runs/run-meiji-temporal-detr-detection"
assets="$(realpath "$repo/outputs/asset-audit")"
python="$assets/temporal-adapter-venv/bin/python"
media="$repo/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v1/videos/video_000/clips/clip_003/media/cam0.mp4"
queue="$repo/.agents/skills/training-queue/scripts/training_queue.sh"
: "${TRAINING_QUEUE_DIR:?Set the parent-verified absolute shared queue path}"
: "${CODEX_SESSION_ID:?Set the active Codex session ID}"
: "${TENNIS_LAB_DINO_EXTENSION:?Set the verified absolute extension path}"
: "${TRT_WORKSPACE_MIB:?Set the agreed TensorRT workspace limit in MiB}"
export TRAINING_QUEUE_DIR
graph_root="${TEMPORAL_ONNX_ROOT:-$assets/onnx-repro}"
variant=plugin-fp16
graphs="$graph_root/$model_id/$variant"
out="$assets/gpu-smoke/$model_id/$variant"
runner=(env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "PYTHONPATH=$repo:$run_dir" \
  "$python" -B "$run_dir/verify_temporal_onnx.py")
common=(--assets "$assets" --media "$media" --model "$model_id" --start 0 --count 6)

printf -v pt_job '%q ' env "TENNIS_LAB_DINO_EXTENSION=$TENNIS_LAB_DINO_EXTENSION" \
  "${runner[@]}" capture "${common[@]}" --backend pt16 --out "$out/pt16.npz"
bash "$queue" add "$pt_job" --name "i2707-$model_id-pt16-smoke" \
  --provider codex --session "$CODEX_SESSION_ID" --issue 2707 --resource half

# Enqueue this payload after the PT16 receipt is available.
printf -v trt_build '%q ' "${runner[@]}" build --model "$model_id" \
  --graphs "$graphs" --workspace-mib "$TRT_WORKSPACE_MIB"
printf -v trt_smoke '%q ' "${runner[@]}" capture "${common[@]}" \
  --backend trt16 --graphs "$graphs" --out "$out/trt16.npz" --repeat
printf -v trt_compare '%q ' "${runner[@]}" compare --reference "$out/pt16.npz" \
  --candidate "$out/trt16.npz" --receipt "$out/parity.json"
printf -v require_pt '%q ' test -s "$out/pt16.json"
bash "$queue" add "$require_pt && $trt_build && $trt_smoke && $trt_compare" \
  --name "i2707-$model_id-$variant-smoke" \
  --provider codex --session "$CODEX_SESSION_ID" --issue 2707 --resource all
```

PT16 six-frame smoke estimates are 1–3 GiB and 45–95 ms/frame for TAQ, and 1.5–4.5 GiB and 75–150 ms/frame for MeMOTR, plus startup time. The `half` queue setting assumes a co-running workload with enough measured memory headroom. The combined TensorRT build and smoke reserves `all` because tactic selection can require more GPU memory than steady inference. Initial build estimates are 2–8 minutes for TAQ and 3–12 minutes for MeMOTR with the additional memory plan. Allow roughly 0.1–0.25 GiB of plans and 1–2 GiB of private working files per model when retaining both sampler variants. These are planning ranges. The smoke records wall time and PyTorch allocator peaks. TensorRT allocations require a device-level peak measurement for the full speed/VRAM experiment.

If the plugin graph fails to parse or run, use the explicit `grid-fp16` route and repeat the checks before assigning a TRT16 result. Preserve the parser or parity failure and the variant identity. An engine that delegates learned query updates to PyTorch would be a separate hybrid condition. For a capacity failure, re-export at a declared larger bound and recheck parity. Record TRT16 as unavailable for a route that cannot preserve the native histories, filtered outputs or IDs.
