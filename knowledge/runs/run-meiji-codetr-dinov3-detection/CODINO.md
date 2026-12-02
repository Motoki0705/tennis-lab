# Co-DINO Swin-L and ViT-L

## Official releases

Both configurations come from the authors' [Sense-X/Co-DETR model zoo](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/README.md#objects365-pre-trained-co-detr). The measured model IDs use that MMDetection 2.25.3 implementation at commit `26653521e47157fdd819e764b4bb949057ea9f3b`. OpenMMLab also publishes the 64.1 AP Swin-L in its [MMDetection 3.x port](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/projects/CO-DETR). That downloadable 946,099,183-byte file uses converted state keys such as `backbone.patch_embed.projection.weight`. The authors' files use `backbone.patch_embed.proj.weight`.

| Model ID | Author checkpoint | Bytes | Full detector parameters¹ | COCO val box AP |
| --- | --- | ---: | ---: | ---: |
| `codino-swin-l` | [co_dino_5scale_swin_large_16e_o365tococo.pth](https://drive.google.com/file/d/1ffDz9lGNAjEF7iXzINZezZ4alx6S0KcO/view) | 2,830,384,110 | 235,471,769 | 64.1 single-scale |
| `codino-vit-l` | [pytorch_model.pth](https://huggingface.co/zongzhuofan/co-detr-vit-large-coco/blob/d9cd64127b7f4df31a588477105f88dd1e96e7bb/pytorch_model.pth) | 2,934,763,233 | 365,367,657 | 65.4 single-scale, 65.9 TTA |

¹ Counts from the official model constructors agree with the released ZIP tensor shapes after excluding model buffers and the ViT-L EMA backup. `codino.py` holds the author config paths, byte counts and digest pins. Both digests were computed from the completed downloads on 2026-12-02 JST. ViT-L also matches the pinned model repository's LFS digest.

Swin-L uses the author's [16-epoch COCO config](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/configs/co_dino/co_dino_5scale_swin_large_16e_o365tococo.py), which names the 22-epoch Objects365 initialization. The [ViT-L config](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py) has a 12-epoch COCO schedule. The paper describes a self-supervised EVA-02 encoder and 26 epochs of Objects365 detector pretraining for ViT-L. Its model card gives 65.4 single-scale and 65.9 with TTA. Neither COCO figure is Meiji player recall. [Paper §4.3](https://openaccess.thecvf.com/content/ICCV2023/papers/Zong_DETRs_with_Collaborative_Hybrid_Assignments_Training_ICCV_2023_paper.pdf#page=6) · [ViT-L card](https://huggingface.co/zongzhuofan/co-detr-vit-large-coco/blob/d9cd64127b7f4df31a588477105f88dd1e96e7bb/README.md)

The Co-DETR source is [MIT](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/LICENSE). MMCV and the OpenMMLab 3.x port are Apache-2.0. Checkpoint uses have separate evidence.

| Model | Local research evaluation | Production use | Redistribution |
| --- | --- | --- | --- |
| Swin-L | Authors release it ungated for model-zoo evaluation and document checkpoint testing | Weight-specific permission unconfirmed | Weight-specific permission unconfirmed |
| ViT-L | Ungated author release, Apache-2.0 in the weight repository | Apache-2.0 is stated by the publisher. Confirm rights for the intended deployment and training lineage before adoption | The publisher's Apache-2.0 conditions apply. Confirm third-party rights before redistributing weights or derived plans |

Objects365 describes its dataset as academic use and publishes distinct terms for annotations and images. COCO also distinguishes annotations from image rights. This experiment uses the authors' research releases for local evaluation, with the existing Meiji inputs. [Objects365 terms](https://www.objects365.org/download.html) · [COCO terms](https://cocodataset.org/#termsofuse) · [ViT-L weight repository](https://huggingface.co/zongzhuofan/co-detr-vit-large-coco)

## Inference contract

- OpenCV loads uint8 BGR. The single-scale test transform caps the long side at 2,048 and the short side at 1,280, preserves aspect ratio, and rounds each axis. Convert to RGB, normalize with mean `[123.675, 116.28, 103.53]` and standard deviation `[58.395, 57.12, 57.375]`, then zero-pad the normalized image to divisor 32. Batches use the maximum padded canvas and preserve each image's valid region. A 1,920 × 1,080 Meiji image becomes 2,048 × 1,152.
- The query head uses five feature levels and 80 foreground labels. The `detr` evaluation path uses the backbone, neck and query head. ATSS, RPN and RoI heads are included in the checkpoint parameter count. Training initializers and the Swin optimizer state are unused in inference. The ViT-L EMA hook saves the smoothed weights at the ordinary model keys and the unsmoothed backup at `ema_*`.
- The final decoder layer uses global sigmoid top-k across queries and classes. The NMS-enabled Swin config takes top 900 before Soft-NMS and keeps up to 300 afterwards. ViT-L takes top 1,500 and keeps up to 1,000. Official MMCV uses class-aware linear Soft-NMS with IoU 0.8, minimum decayed score 0.001 and offset 0. The adapter retains COCO person label 0 (category ID 1) after the all-class cap, with native pixel `xyxy` and the decayed scores. The comparison fixes the official output rows as the model-specific condition and uses the existing scorer for the common 0.50 cutoff. The Meiji reference has partial labels, so precision and AP are N/A.
- PT16 uses CUDA autocast with the native MMCV 1.5 deformable attention kernel at an explicit FP32 accumulation boundary. The CPU reference and ONNX trace use MMCV's PyTorch GridSample path. ONNX exports only final logits and normalized `cxcywh`. Soft-NMS runs through the same MMCV CPU kernel for both backends. The export fixes Meiji spatial size and compiles B=1 and B=2 independently. The standard TRT16 measurement path requires passed detection and reverse-order parity for the exact plan and batch. The diagnostic path requires an explicit failed receipt.

[Official query decoding](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/models/co_deformable_detr_head.py) · [Co-DETR test path](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/models/co_detr.py) · [MMCV Soft-NMS](https://github.com/open-mmlab/mmcv/blob/235c0253ab8806a2a2ee6954b4258a95358497ac/mmcv/ops/nms.py)

## Local setup and qualification

Use the worktree's shared Python 3.11 and PyTorch 2.13.0+cu130. `setup` installs eight pinned Python packages to an isolated target and builds the MMCV 1.5 inference operators for sm_120 with CUDA 13 and Ninja. PyTorch's repo-native DINO MSDA wrapper uses a different binding and precision contract. The selected binding builds the exact MMCV CUDA forward kernel with the removed THC include omitted and the official CPU Soft-NMS. Other legacy ops raise if invoked. On CPU the upstream model selects its official PyTorch attention path.

```bash
run=knowledge/runs/run-meiji-codetr-dinov3-detection
export CODINO_ASSETS="$PWD/outputs/tennis_scene/evaluate/co-detr-dinov3/assets"
tl parent-local-jobs start --name codino-setup --cpu-slots 1 --memory-mib 3584 \
  -- bash "$run/codino_run.sh" setup
```

Download the two named files from the author releases into `$CODINO_ASSETS`, leaving any partial download at a separate path. `codino_run.sh MODEL assets` verifies source checkout, byte count and SHA-256 before model loading. `cpu-smoke` checks the native `video_000/clip_003` cam0 source frame 120 and compares preprocessing and outputs to upstream `simple_test`. CUDA smoke uses frames 120, 122, 124 and 126 at B=1. Each invocation writes its own JSON receipt with native boxes, score rows, input digests, wall time and peak memory.

```bash
out="$PWD/outputs/tennis_scene/evaluate/co-detr-dinov3/qualification"
tl parent-local-jobs start --name codino-swin-cpu --cpu-slots 4 --memory-mib 16384 \
  -- bash "$run/codino_run.sh" codino-swin-l cpu-smoke --output "$out/swin-cpu.json"
tl parent-local-jobs start --name codino-vit-cpu --cpu-slots 4 --memory-mib 16384 \
  -- bash "$run/codino_run.sh" codino-vit-l cpu-smoke --output "$out/vit-cpu.json"

main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
export TRAINING_QUEUE_DIR="$main/.training_queue"
queue=.agents/skills/training-queue/scripts/training_queue.sh
model=codino-swin-l
printf -v command '%q ' env "CODINO_ASSETS=$CODINO_ASSETS" \
  bash "$run/codino_run.sh" "$model" gpu-smoke "$out/$model-gpu"
bash "$queue" add "$command" --name "i2702-$model-pt16-smoke" --resource all \
  --provider codex --session "$CODEX_SESSION_ID" --issue 2702
```

Use the same smoke command with `model=codino-vit-l` for the second weight. Each PT16 process caps the Torch allocator at 12 GiB and checks the baseline headroom before inference. The post-image NVML samples and Torch allocator peaks support the 14 GiB qualification decision. TensorRT memory also needs its own measurement because its internal allocations are outside the Torch cap.

## Full-cohort commands

After qualification and the parent's GPU decision, run each model and backend as fresh queue jobs. PT32計測はスコープ外（ユーザー判断 2026-11-25）。Use the fixed 4cam scorer and the hash-pinned 96 images, PyTorch 4/OpenCV 1 threads, 30 warm-ups and 300 synchronized iterations. The timing receipt records the raw batch sequence and stage times. This round uses B=1 for accuracy and speed. [Baseline scoring and timing contract](../run-meiji-player-model-comparison/README.md)

```bash
speed_inputs="$main/.worktree-outputs/parent-2492-issue-2496-primary/person-model-speed-baseline-v1/inputs"
result="$PWD/outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1/$model"
enqueue() {
  local name=$1 command
  shift
  printf -v command '%q ' env "CODINO_ASSETS=$CODINO_ASSETS" \
    bash "$run/codino_run.sh" "$model" "$@"
  bash "$queue" add "$command" --name "i2702-$model-$name" --resource all \
    --provider codex --session "$CODEX_SESSION_ID" --issue 2702
}
enqueue pt16-accuracy accuracy --backend PT16 --output "$result/pt16"
enqueue pt16-speed-b1 speed --backend PT16 --batch-size 1 \
  --inputs "$speed_inputs" --output "$result/pt16"
```

Reuse the qualified B=1 graph and export receipt from `qualification-v1` for the TensorRT build. Build in a fresh directory to retain the qualification artifacts.

```bash
engine="$result/trt-engine-b1"
verified="$PWD/outputs/tennis_scene/evaluate/co-detr-dinov3/qualification-v1/$model-onnx-b1"
mkdir -p "$result"
mkdir "$engine"
cp --reflink=auto -- "$verified"/{export.json,model.onnx,model.onnx.data} "$engine/"
cp -- "$verified.json" "$result/onnx-b1.json"
```

To regenerate the graph, run the CPU export with a fresh engine path.

```bash
tl parent-local-jobs start --name "$model-export-b1" --cpu-slots 4 --memory-mib 17408 \
  -- env "CODINO_ASSETS=$CODINO_ASSETS" bash "$run/codino_run.sh" "$model" export \
  --engine-dir "$engine" --receipt "$result/onnx-b1.json"
```

Continue after the CPU export passes. The build runs in a child process with 1 GiB of TensorRT tactic workspace. The supervisor samples NVML device usage, host `MemAvailable` and process-tree RSS every 0.5 s. It stops the child at the sampled 14 GiB device limit or at the repository's host RAM guard thresholds and only publishes a plan after a successful build. The separate build and parity receipts distinguish a build failure, skipped parity without a plan, and numerical parity failure.

```bash
enqueue trt-build-b1 build --engine-dir "$engine" --receipt "$result/build-b1.json"
enqueue trt-parity-b1 parity --engine-dir "$engine" \
  --inputs "$speed_inputs" --output "$result/parity-b1.json"
```

The first builds logged tactic requests between 1 and 2 GiB. For one retry at 2 GiB, use a separate build directory with the same qualified graph and keep the original receipts.

```bash
retry="$result/trt-workspace-2gib"
retry_engine="$retry/engine-b1"
mkdir -p "$retry"
mkdir "$retry_engine"
cp --reflink=auto -- "$verified"/{export.json,model.onnx,model.onnx.data} "$retry_engine/"
enqueue trt-build-b1-ws2 build --workspace-gib 2 \
  --engine-dir "$retry_engine" --receipt "$retry/build-b1.json"
enqueue trt-parity-b1-ws2 parity --engine-dir "$retry_engine" \
  --inputs "$speed_inputs" --output "$retry/parity-b1.json"
```

The bounded CUDA precision diagnostic uses each of the fixed 96 images once per precision at B=1. CUDA PT32 and PT16 both use the native MMCV CUDA attention kernel with FP32 arithmetic and TF32 disabled. Compare all person rows and those with score ≥ 0.50 using the common detection comparator. Both passes use the 12 GiB Torch allocator cap. The receipt includes completed image counts, memory peaks and any execution failure. This probe has no cohort scoring or timed speed repetitions.

```bash
enqueue cuda-precision-b1 precision-parity \
  --inputs "$speed_inputs" --output "$result/precision-parity-b1.json"
```

The standard TRT16 accuracy and speed commands below require a matching passed parity receipt. The two 4 GiB plans used the diagnostic commands in the results section. Batch 2 remains unmeasured. The comparison prioritizes the B=1 main conditions, and ViT-L's dense attention matrix alone doubles from 2.53 to 5.06 GiB in FP16 at B=2. [Diagnostic commands and results](#full-cohort-measurement-after-failed-parity)

```bash
qualified="$result/trt-workspace-4gib"
engine="$qualified/engine-b1"
enqueue trt16-accuracy accuracy --backend TRT16 --engine-dir "$engine" \
  --parity "$qualified/parity-b1.json" --output "$result/trt16"
enqueue trt16-speed-b1 speed --backend TRT16 --engine-dir "$engine" \
  --parity "$qualified/parity-b1.json" --inputs "$speed_inputs" --output "$result/trt16" \
  --conversion "$result/onnx-b1.json" --conversion "$qualified/build-b1.json"
```

## Qualification results

Both PT16 smoke jobs completed on the RTX 5060 Ti with PyTorch 2.13.0+cu130, four Torch threads, one OpenCV thread and TF32 disabled. Their queue records pin execution commit `3d3bb4bc27fe284b0f42eff8caac8489123073e4` and an empty working-tree patch. Both used the same four decoded images from `video_000/clip_003` cam0. Every score was finite and in [0, 1], and all boxes had positive area within the source image bounds.

| Model | Frame | Wall (ms) | Person rows | Score ≥ 0.50 | Highest score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-L | 120 | 4,384.837 | 87 | 9 | 0.86749 |
| Swin-L | 122 | 628.512 | 74 | 9 | 0.85729 |
| Swin-L | 124 | 673.712 | 81 | 9 | 0.85872 |
| Swin-L | 126 | 617.846 | 71 | 9 | 0.85294 |
| ViT-L | 120 | 10,345.204 | 211 | 9 | 0.84872 |
| ViT-L | 122 | 1,369.422 | 198 | 9 | 0.84209 |
| ViT-L | 124 | 1,275.251 | 192 | 9 | 0.83973 |
| ViT-L | 126 | 1,365.571 | 215 | 9 | 0.83387 |

| Model | Load (s) | Torch allocated / reserved peak (GiB) | NVML sampled total / delta (GiB) |
| --- | ---: | ---: | ---: |
| Swin-L | 6.209 | 3.117 / 4.520 | 4.953 / 4.561 |
| ViT-L | 12.326 | 9.157 / 10.006 | 10.439 / 10.047 |

The wall times start with decoded BGR and end with synchronized native pixel boxes and scores. The first row per model is cold. NVML samples were taken before load and after each image. Both sampled peaks were below 14 GiB at B=1. Batch 2 needs separate qualification. For ViT-L, one dense global-attention matrix already uses 2.53 GiB in FP16 at B=1 and doubles at B=2.

The full smoke receipts are under `outputs/tennis_scene/evaluate/co-detr-dinov3/qualification-v1` in the execution worktree. Each GPU job ID also identifies its reproduction bundle and terminal log in the shared training queue. The CPU job IDs refer to the local job records.

| Smoke | Receipt SHA-256 | Job ID |
| --- | --- | --- |
| `codino-swin-l-gpu/smoke.json` | `d4e71676ed4469ffac52117feb3ffcd1c3df33d1f7d2b195f45b34c5645c7bf1` | `0-8203854848164041309_2026-12-01T17-12-31-835958690Z_1281618_i2702-codino-swin-l-pt16-smoke.job` |
| `codino-vit-l-gpu/smoke.json` | `8481ef9ef92ae1a38f8fc0b65fd66125d097622124f2c23c2d7a9b331334286f` | `0-8203854847732088326_2026-12-01T17-12-32-267911673Z_1282067_i2702-codino-vit-l-pt16-smoke.job` |
| `swin-cpu.json` | `11c4cbd00b503392a021ae24643d9cbeb278299356855abe79cf2188752bd9dd` | `20261201T171228Z_cc03b4ffcb57_codino-swin-l-cpu-smoke` |
| `vit-cpu.json` | `9404bfa307b108ba52f4c121a6f74afe76c889aa5aba4d06837f36fc6fe8bd9f` | `20261201T170947Z_8db956cae2e2_codino-vit-l-cpu-smoke` |

On source frame 120, both CPU FP32 adapters matched upstream `simple_test` exactly for the prepared tensor, pixel boxes and scores.

| Model | CPU person rows | Score ≥ 0.50 | Highest score | First adapter call (s) | Process peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-L | 83 | 9 | 0.86630 | 113.88 | 14.86 |
| ViT-L | 219 | 9 | 0.84786 | 186.94 | 15.18 |

The common detection comparator paired the CPU FP32 and CUDA PT16 outputs for that frame. The unfiltered outputs of both models failed the shared IoU and missing/extra limits. At the predeclared common score of 0.50, all 9 rows matched in both models. ViT-L remained below the shared IoU P05 limit of 0.98. This one-frame comparison spans precision and attention-kernel differences. TRT16 parity will compare against CUDA PT16 for the matching plan and batch.

| Model | Score filter | Matched / CPU rows | Missing / extra | Matched IoU P05 | Absolute score difference P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Swin-L | All | 79 / 83 | 4 / 8 | 0.86567 | 0.00531 |
| Swin-L | ≥ 0.50 | 9 / 9 | 0 / 0 | 0.98202 | 0.00149 |
| ViT-L | All | 200 / 219 | 19 / 11 | 0.82443 | 0.00612 |
| ViT-L | ≥ 0.50 | 9 / 9 | 0 / 0 | 0.97569 | 0.00186 |

Both B=1 CPU exports completed and passed `onnx.checker`. Each contains 60 standard `GridSample` nodes and takes FP32 pixels of shape `[1, 3, 1152, 2048]`. ViT-L retains symbolic batch and query axes on its output annotations. The runtime contract checks the resolved output dimensions. [TensorRT build outcome](#tensorrt-build-and-parity)

| Model | CPU export (s) | Graph + external data (bytes) | Graph SHA-256 | External data SHA-256 |
| --- | ---: | ---: | --- | --- |
| Swin-L | 200.71 | 470,779,455 | `d8f33d90dfcbb00d0a1b56d5d3f4cd3d2071601aaf8a5fcecf79127a3532eea6` | `7cae947fd2a70c7414d39685bbeadde14ddd6f664ea904982f7a03887a541053` |
| ViT-L | 289.09 | 701,498,617 | `7788ed0a5301481ac88f92ada347ab9855fec80fdb5c1c149a6f446b7e86230e` | `ebfca4eba22adcdc9101c6bf8caabd03668d75d573c35e44eca16dfae3b69dbd` |

## Pre-run time and storage estimates

PT16 projections use the median of the three warm smoke images for each model. Multiply by 6,844 for accuracy, then add source video decoding, scoring and writing. Speed uses 30 warm-ups and 300 timed calls, plus the measured model load and cold call. Both projections assume sustained smoke throughput. The fixed 96-image schedule supplies the measured P50/P95.

| Model/backend, B=1 | Inference time for 6,844 images | Full speed run time | VRAM basis | Disk planning bounds |
| --- | ---: | ---: | --- | --- |
| Swin-L PT16 | ~72 min | ~3.6 min | 4.95 GiB sampled NVML | 2.83 GB checkpoint, up to ~0.25 GB predictions |
| ViT-L PT16 | ~156 min | ~7.9 min | 10.44 GiB sampled NVML | 2.93 GB checkpoint, up to ~0.82 GB predictions |
| Swin-L TRT16 | Unmeasured | Unmeasured | Default tactic workspace cap 1 GiB | 0.47 GB measured ONNX, plan size unmeasured |
| ViT-L TRT16 | Unmeasured | Unmeasured | Default tactic workspace cap 1 GiB | 0.70 GB measured ONNX, plan size unmeasured |

Prediction storage estimates use the per-image cap and an approximate 120 bytes per detection row. CPU export also needs space for a temporary FP32 graph. The measured PT16 storage, full-job durations and failed build timings are below.

## Stage 1 results

All ten queue receipts identify execution commit `829cda0d08fde4b5347a26e28a565d8f7c31266a`, the exclusive GPU slot and an empty worktree patch. The evidence index records the terminal state, exit code, job ID and SHA-256 of each original receipt, log and queue record. It also pins the saved predictions and retains numerical metrics before rounding. Raw receipts and predictions are under `outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1` in the execution worktree. Queue logs and reproduction bundles are under the shared `.training_queue`. [Stage 1 evidence](stage1-evidence.json)

### PT16 accuracy

Both prediction files passed the existing reader against all 6,844 reference image IDs. Their SHA-256 values match the accuracy receipts. CPU replay through the existing scorer reproduced both complete score receipts on the same 26,276 eligible pseudo boxes. The main columns use official postprocessing with no added cutoff. The small stratum has 13,330 reference boxes with height below 80 pixels.

| Model | Recall@0.50 / @0.75 (%) | Small recall@0.50 / @0.75 (%) | Score ≥0.50 recall@0.50 / @0.75 (%) | Misses at IoU 0.50 | Matched IoU median / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-L PT16 | 99.04 / 49.00 | 98.78 / 44.67 | 97.51 / 47.80 | 253 | 0.74871 / 0.88995 |
| ViT-L PT16 | 99.14 / 49.93 | 98.96 / 45.64 | 97.71 / 48.72 | 225 | 0.75062 / 0.89123 |

On this pseudo-reference, Swin-L and ViT-L improved Recall@0.50 by 0.84 and 0.95 percentage points over ECDet-L O365 PT16 and Recall@0.75 by 2.01 and 2.94 points over DINO Swin-L PT16. The reference comes from deployed GVHMR-derived SMPL reprojections, with eligibility and clip selection fixed by the existing bundle. Other people can appear without labels, so precision and AP remain unavailable. The accuracy figures measure agreement with this reference. [Existing comparison table](../run-meiji-player-model-comparison/conditions.csv) · [Reference construction](../run-meiji-multiview-player-evaluation/README.md)

The Swin-L prediction file contains 460,470 person rows and 43,996,286 bytes. ViT-L contains 1,397,610 rows and 132,209,398 bytes. Queue capture to completion took 77.20 min and 140.05 min respectively, including initialization, video reads, scoring and artifact writes.

### PT16 timing and memory

The verified speed receipts contain 30 warm-ups and 300 timed repetitions following the same ordered schedule over 96 predecoded BGR images at B=1. The RTX 5060 Ti ran with PyTorch `2.13.0+cu130`, four Torch threads, one OpenCV thread and TF32 disabled. Stage wall includes preprocessing through pixel-space boxes returned to CPU. CUDA events measure the model column. NVML delta uses the pre-load baseline.

| Model | Stage wall P50 / P95 (ms/image) | Model GPU P50 / P95 (ms/image) | Images/s | NVML sampled total / delta (GiB) | Torch allocated / reserved peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-L PT16 | 618.92 / 653.38 | 553.18 / 568.77 | 1.612 | 4.964 / 4.561 | 3.117 / 4.520 |
| ViT-L PT16 | 1,200.13 / 1,254.66 | 1,134.40 / 1,142.46 | 0.829 | 10.451 / 10.047 | 9.157 / 10.006 |

The timing jobs took 5.18 min and 8.26 min from queue capture to completion. ECDet-L O365 PT16 measured 52.91 ms/image P50 under the same timing contract, making Swin-L 11.70× and ViT-L 22.68× as slow in stage wall P50. [Existing comparison table](../run-meiji-player-model-comparison/conditions.csv)

### TensorRT build and parity

TensorRT `10.14.1.48.post1` returned Error Code 10 for `ForeignNode[graph_input_cast0...graph_output_cast0]` during tactic selection in every build at 1 and 2 GiB. It logged a skipped tactic whose request exceeded the configured workspace. The 2 GiB retries ran at `7f9ad8c30cc8740a8a1e90cfe79631ccede7a467`. Both verified ONNX file hashes and the export manifests matched the 1 GiB inputs. [Initial attempts](stage1-evidence.json) · [Retry receipts and hashes](trt-ws2-evidence.json) · [NVIDIA TensorRT 10 Python API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html)

| Model | Workspace (GiB) | Skipped tactic request (bytes) | Build supervisor wall (s) | Sampled NVML peak (GiB) | Min. host available / peak process-tree RSS (GiB) | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Swin-L | 1 | 1,540,067,216 | 140.12 | 4.775 | 28.235 / 6.916 | `not_run` |
| Swin-L | 2 | 2,613,809,040 | 179.49 | 4.822 | 28.315 / 6.830 | `not_run` |
| ViT-L | 1 | 1,770,403,184 | 137.68 | 4.849 | 28.131 / 6.692 | `not_run` |
| ViT-L | 2 | 2,844,145,008 | 166.31 | 4.947 | 28.564 / 6.567 | `not_run` |

Each retry's logged request rose by exactly 1 GiB with the cap. Both retries stayed below the sampled 14 GiB device guard and above the host RAM guard thresholds. All four builds failed before plan publication, and the parity invocations stopped at the missing-plan check. The 1–2 GiB attempts yielded no full-cohort or timing measurements. ViT-L also emitted an FP16 layer normalization warning during both builds.

#### Builder diagnostics

The archived RT-DETRv4, EdgeCrafter and RF-DETR builds use 1 GiB, 1.5 GiB and 2 GiB of workspace respectively. They share the strongly typed builder, disabled TF32 and the default optimization level 3. Co-DINO retains its fixed B=1 ONNX shape and uses the RT-DETRv4 workspace for the first diagnostic builds. RT-DETRv4 and EdgeCrafter tested FP32 score and softmax regions in separate attention experiments. Co-DINO's ONNX already keeps GridSample, Softmax and explicit LayerNormalization in FP32. Changing layer precision would define a separate condition. [RT-DETRv4](../run-meiji-player-model-comparison/rtdetrv4.md) · [EdgeCrafter](../run-meiji-player-model-comparison/EDGECRAFTER.md) · [RF-DETR builder](../run-meiji-player-model-comparison/rfdetr.py) · [Builder optimization levels](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/builder-performance.html)

The verbose full-detector builds for Swin-L and ViT-L reached Myelin tactic profiling. TensorRT fused each detector to one `ForeignNode[graph_input_cast0...graph_output_cast0]`. The node metadata spans the backbone, neck, encoder and decoder. In `pass.cpp:2006: run_passes` the planner exceeded its internal budget, skipped the only timed tactic and returned Error Code 10. The compiler's budget and reported need are separate from the configured workspace and sampled NVML peak. The four diagnostic builds used the 14 GiB device and host RAM guards and a 14-minute limit. [Verbose logs, build receipts and graph hashes](trt-diagnostic-evidence.json)

| Scope | Workspace (GiB) | Optimization level | Myelin budget / need (bytes) | Build wall (s) | Sampled NVML peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-L full detector | 1 | 3 | 1,540,067,216 / 2,950,310,912 | 206.84 | 4.917 |
| Swin-L full detector | 1 | 0 | 1,540,067,216 / 2,871,855,104 | 99.65 | 0.906 |
| ViT-L full detector | 2 | 3 | 2,844,145,008 / 2,896,959,488 | 162.02 | 4.738 |
| Swin-L query head | 1 | 3 | 1,117,737,488 / 2,872,595,584 | 85.94 | 4.683 |

Level 0 changed Swin-L's tactic search while retaining the graph and tensor types. It reduced the reported need by 78,455,808 bytes. In ViT-L the internal budget exactly matches the earlier 2 GiB retry's skipped-tactic request. The planner reported a deficit of 52,814,480 bytes with at least 24.572 GiB of host RAM available. The Swin-L query head reproduced the same Myelin budget failure, and its reported need was 97.37% of the full Swin-L graph's at the matching settings. This localizes most of the reported memory need to the query head, which includes deformable attention. The cost of each operator within it remains unmeasured.

```bash
for level in 3 0; do
  diagnosis="$result/trt-verbose-level$level"
  mkdir -p "$diagnosis"
  mkdir "$diagnosis/engine-b1"
  cp --reflink=auto -- "$verified"/{export.json,model.onnx,model.onnx.data} "$diagnosis/engine-b1/"
  enqueue "trt-verbose-level$level" build --workspace-gib 1 \
    --diagnostic-optimization-level "$level" --engine-dir "$diagnosis/engine-b1" \
    --receipt "$diagnosis/build-b1.json"
done
```

To isolate the Swin-L query head at the same 1 GiB and level 3 as the full-detector control, extract it on CPU from the original typed ONNX at its five B=1 FP16 neck outputs. It retains 7,041 byte-identical nodes, including all 60 GridSample nodes and three shared scalar constants named under the backbone. ONNX checker passed in the CPU extraction run, which took 11.79 s including verification. A query-head plan accepts the five feature maps and only qualifies that partition. [CPU receipt and tensor bindings](trt-diagnostic-evidence.json)

```bash
full="$PWD/outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1"
model=codino-vit-l
diag="$full/$model/trt-verbose-level3-ws2"
mkdir -p "$diag"
mkdir "$diag/engine-b1"
cp --reflink=auto -- "$full/$model/trt-workspace-2gib/engine-b1/"{export.json,model.onnx,model.onnx.data} \
  "$diag/engine-b1/"
enqueue trt-verbose-level3-ws2 build --workspace-gib 2 --diagnostic-optimization-level 3 \
  --engine-dir "$diag/engine-b1" --receipt "$diag/build-b1.json"

model=codino-swin-l
diag="$full/$model/trt-query-head-b1"
mkdir -p "$diag"
bash "$run/codino_run.sh" "$model" export \
  --query-head-source "$full/$model/trt-verbose-level3/engine-b1" \
  --engine-dir "$diag/engine-b1" --receipt "$diag/export-query-head-b1.json"
enqueue trt-query-head-level3 build --workspace-gib 1 --diagnostic-optimization-level 3 \
  --diagnostic-query-head --engine-dir "$diag/engine-b1" --receipt "$diag/build-b1.json"
```

#### Full-detector qualification at 4 GiB

The parent authorized one additional build for each full B=1 detector at 4 GiB of tactic workspace. This changes the build resource limit and keeps the verified ONNX graph, tensor precision, strongly typed builder and default optimization level 3. The 14 GiB device and host RAM guards and 14-minute build limit apply to each model. The qualification invokes parity after each successful build, using the first four fixed timing inputs and repeating TRT16 in reverse order. Verbose output stays in each model's build log so a planner failure retains the budget and need. The same queue job runs both models in separate processes and records their results separately.

```bash
full="$PWD/outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1"
for model in codino-swin-l codino-vit-l; do
  qualified="$full/$model/trt-workspace-4gib"
  mkdir -p "$qualified"
  mkdir "$qualified/engine-b1"
  cp --reflink=auto -- "$full/$model/trt-workspace-2gib/engine-b1/"{export.json,model.onnx,model.onnx.data} \
    "$qualified/engine-b1/"
done
printf -v command '%q ' env "CODINO_ASSETS=$CODINO_ASSETS" \
  bash "$run/codino_trt16_qualify.sh" "$full" "$speed_inputs"
bash "$queue" add "$command" --name i2702-codino-trt16-qualify-4gib-b1 --resource all \
  --provider codex --session "$CODEX_SESSION_ID" --issue 2702
```

Both builds published plans at 4 GiB, so the 1–2 GiB planner failure no longer blocked these exports. The two plans used the same B=1 ONNX hashes as the prior attempts. The job exited 1 because both four-image, all-person-row comparisons failed the shared criteria. Both TRT16 reverse-order checks passed with zero missing and extra boxes, IoU P05 of 1.0, and zero coordinate and score differences at P95. The recorded `criteria.reference` string is a fixed label from the shared comparator. The cross-backend reference was CUDA PT16, and the order check compared TRT16 with itself. [Plans, raw receipts, logs and reference metadata](trt-4gib-qualification-evidence.json)

| Model | Build wall (s) | Build NVML peak (GiB) | PT16→TRT16 IoU P05 | Absolute score difference P95 | Missing / extra (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swin-L | 195.72 | 4.716 | 0.77856 | 0.01148 | 8.12 / 11.84 |
| ViT-L | 162.57 | 4.859 | 0.70909 | 0.01066 | 10.95 / 10.07 |

#### Full-cohort measurement after failed parity

The explicit `--parity-failed-diagnostic` flag takes the failed `--parity` receipt for the exact B=1 TRT16 plan, model, weights and fixed timing inputs. Accuracy and speed save `measurement_status: parity_failed_diagnostic` with the original comparison status and receipt hash. The diagnostic full-cohort accuracy records device memory before load, after load and after each image. Speed uses the baseline timing protocol's sampled NVML peak. Both use fresh processes and retain the four-image parity evidence for interpretation. [Protocol and precedent](../run-meiji-player-model-comparison/README.md)

Both diagnostic accuracy processes completed all 6,844 images. Device peak sampled during accuracy was 3,798.54 MiB for Swin-L and 3,912.09 MiB for ViT-L. In the speed process the peaks were 3,683.44 and 3,923.02 MiB, with deltas of 3,270.00 and 3,509.58 MiB above the corresponding pre-load samples. The full conditions table uses the speed-process delta and stage wall percentiles. [Accuracy and latency comparison](COMPARISON.md#accuracy-and-latency) · [Timing and peak memory receipts](comparison/trt16-full-cohort-evidence.json)

The full-cohort comparator used PT16 as the reference on the same 6,844 images. It matched boxes one-to-one within each image at IoU ≥0.50. Missing and extra fractions use PT16 and TRT16 row counts respectively. Each score ≥0.50 comparison filters both sets before matching. [Shared comparator](../../../src/utils/inference_benchmark.md#出力のparity) · [Full-cohort evidence](comparison/trt16-full-cohort-evidence.json)

| Model | Person rows | Matched / PT16 rows | IoU P05 | Absolute score diff P95 | Missing / extra (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Swin-L | All | 413,260 / 460,470 | 0.77117 | 0.01108 | 10.253 / 10.119 |
| Swin-L | Score ≥0.50 | 43,152 / 43,240 | 0.94160 | 0.00737 | 0.204 / 0.148 |
| ViT-L | All | 1,267,195 / 1,397,610 | 0.70471 | 0.00769 | 9.331 / 9.461 |
| ViT-L | Score ≥0.50 | 43,128 / 43,159 | 0.94665 | 0.00969 | 0.072 / 0.111 |

Filtering reduced both missing and extra fractions below 1%, and both score differences met the 0.01 limit. The high-score box coordinates still differed enough for IoU P05 to fall below the 0.98 threshold in both plans. This establishes a conversion parity failure with residual localization differences at the common score. Low-score row instability explains part of the full-set discrepancy. The stage-level evidence leaves the responsible operation unidentified, and the four-image reverse check passed. Both plans are measured diagnostic points outside the Pareto frontier. [Full-cohort evidence](comparison/trt16-full-cohort-evidence.json) · [Reverse-order receipts](trt-4gib-qualification-evidence.json)

```bash
full="$PWD/outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1"
printf -v command '%q ' env "CODINO_ASSETS=$CODINO_ASSETS" \
  bash "$run/codino_trt16_diagnostic.sh" "$full" "$speed_inputs"
bash "$queue" add "$command" --name i2702-codino-trt16-full-diagnostic-b1 --resource all \
  --provider codex --session "$CODEX_SESSION_ID" --issue 2702
```

### Limited CUDA FP32/PT16 comparison

Swin-L completed all 96 images in each precision under the same native CUDA MMCV attention path. The common comparator found a difference in IoU and row coverage even with the CUDA attention implementation held fixed. At score ≥0.50, all 612 reference rows matched with an absolute coordinate difference P95 of 0.359 pixels. IoU P05 remained below the shared 0.98 threshold. [Shared comparator contract](../../../src/utils/inference_benchmark.md#出力のparity)

| Score filter | Matched / CUDA PT32 rows | Missing / extra | Matched IoU P05 | Absolute score difference P95 |
| --- | ---: | ---: | ---: | ---: |
| All | 5,906 / 6,365 | 459 / 407 | 0.85025 | 0.00726 |
| ≥0.50 | 612 / 612 | 0 / 0 | 0.97114 | 0.00385 |

ViT-L stopped on the first CUDA FP32 image. The allocator failed a 5.06 GiB request with its 12 GiB cap, with peak Torch allocated/reserved at 11.72/11.84 GiB. Its NVML snapshots cover setup through model load because there were zero completed images. The ViT-L precision comparison is unavailable on this configuration.
