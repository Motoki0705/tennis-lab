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
- PT16 uses CUDA autocast with the native MMCV 1.5 deformable attention kernel at an explicit FP32 accumulation boundary. The CPU reference and ONNX trace use MMCV's PyTorch GridSample path. ONNX exports only final logits and normalized `cxcywh`. Soft-NMS runs through the same MMCV CPU kernel for both backends. The export fixes Meiji spatial size and compiles B=1 and B=2 independently. TRT16 measurement requires a passed common-detection parity receipt against PT16 for that plan and batch, including reversed image order.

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

After qualification and the parent's GPU decision, run each model and backend as fresh queue jobs. PT32計測はスコープ外（ユーザー判断 2026-11-25）。Use the [fixed 4cam scorer and input contract](../run-meiji-player-model-comparison/README.md) and hash-pinned 96 images, PyTorch 4/OpenCV 1 threads, 30 warm-ups and 300 synchronized iterations. The timing receipt records the raw batch sequence and stage times. Keep B=1 accuracy and B=1/B=2 speed in separate cases.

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

The bounded CUDA precision diagnostic uses each of the fixed 96 images once per precision at B=1. CUDA PT32 and PT16 both use the native MMCV CUDA attention kernel with FP32 arithmetic and TF32 disabled. Compare all person rows and those with score ≥ 0.50 using the common detection comparator. Both passes use the 12 GiB Torch allocator cap. The receipt includes completed image counts, memory peaks and any execution failure. This probe has no cohort scoring or timed speed repetitions.

```bash
enqueue cuda-precision-b1 precision-parity \
  --inputs "$speed_inputs" --output "$result/precision-parity-b1.json"
```

Use the matching passed parity receipt for TRT16 accuracy and speed. For an optional B=2 speed result, use `--batch-size 2` with a distinct engine, export/build/parity receipts, and a separate speed process. Qualify B=2 memory before scheduling speed.

```bash
enqueue trt16-accuracy accuracy --backend TRT16 --engine-dir "$engine" \
  --parity "$result/parity-b1.json" --output "$result/trt16"
enqueue trt16-speed-b1 speed --backend TRT16 --engine-dir "$engine" \
  --parity "$result/parity-b1.json" --inputs "$speed_inputs" --output "$result/trt16" \
  --conversion "$result/onnx-b1.json" --conversion "$result/build-b1.json"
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

Both B=1 CPU exports completed and passed `onnx.checker`. Each contains 60 standard `GridSample` nodes and takes FP32 pixels of shape `[1, 3, 1152, 2048]`. ViT-L retains symbolic batch and query axes on its output annotations. The runtime contract checks the resolved output dimensions. TensorRT build and parity are pending.

| Model | CPU export (s) | Graph + external data (bytes) | Graph SHA-256 | External data SHA-256 |
| --- | ---: | ---: | --- | --- |
| Swin-L | 200.71 | 470,779,455 | `d8f33d90dfcbb00d0a1b56d5d3f4cd3d2071601aaf8a5fcecf79127a3532eea6` | `7cae947fd2a70c7414d39685bbeadde14ddd6f664ea904982f7a03887a541053` |
| ViT-L | 289.09 | 701,498,617 | `7788ed0a5301481ac88f92ada347ab9855fec80fdb5c1c149a6f446b7e86230e` | `ebfca4eba22adcdc9101c6bf8caabd03668d75d573c35e44eca16dfae3b69dbd` |

## Full-run time and storage estimates

PT16 projections use the median of the three warm smoke images for each model. Multiply by 6,844 for accuracy, then add source video decoding, scoring and writing. Speed uses 30 warm-ups and 300 timed calls, plus the measured model load and cold call. Both projections assume sustained smoke throughput. The fixed 96-image schedule supplies the measured P50/P95.

| Model/backend, B=1 | Inference time for 6,844 images | Full speed run time | VRAM basis | Disk planning bounds |
| --- | ---: | ---: | --- | --- |
| Swin-L PT16 | ~72 min | ~3.6 min | 4.95 GiB sampled NVML | 2.83 GB checkpoint, up to ~0.25 GB predictions |
| ViT-L PT16 | ~156 min | ~7.9 min | 10.44 GiB sampled NVML | 2.93 GB checkpoint, up to ~0.82 GB predictions |
| Swin-L TRT16 | Unmeasured | Unmeasured | Build and runtime unmeasured. Default tactic workspace cap 1 GiB | 0.47 GB measured ONNX, plan size unmeasured |
| ViT-L TRT16 | Unmeasured | Unmeasured | Build and runtime unmeasured. Default tactic workspace cap 1 GiB | 0.70 GB measured ONNX, plan size unmeasured |

Prediction storage uses the per-image cap and an approximate 120 bytes per detection row. Allow additional host disk space for the temporary FP32 graph during CPU export. TensorRT build time, total build memory and plan size depend on parser and tactic selection and have no measured basis yet.
