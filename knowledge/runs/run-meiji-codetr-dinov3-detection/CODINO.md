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

engine="$result/trt-engine-b1"
tl parent-local-jobs start --name "$model-export-b1" --cpu-slots 4 --memory-mib 16384 \
  -- env "CODINO_ASSETS=$CODINO_ASSETS" bash "$run/codino_run.sh" "$model" export \
  --engine-dir "$engine" --receipt "$result/onnx-b1.json"
```

Continue after a successful CPU export and build memory qualification. The build and parity commands produce separate receipts.

```bash
enqueue trt-build-b1 build --engine-dir "$engine" --receipt "$result/build-b1.json"
enqueue trt-parity-b1 parity --engine-dir "$engine" \
  --inputs "$speed_inputs" --output "$result/parity-b1.json"
```

Use the matching passed parity receipt for TRT16 accuracy and speed. For an optional B=2 speed result, use `--batch-size 2` with a distinct engine, export/build/parity receipts, and a separate speed process. Qualify B=2 memory before scheduling speed.

```bash
enqueue trt16-accuracy accuracy --backend TRT16 --engine-dir "$engine" \
  --parity "$result/parity-b1.json" --output "$result/trt16"
enqueue trt16-speed-b1 speed --backend TRT16 --engine-dir "$engine" \
  --parity "$result/parity-b1.json" --inputs "$speed_inputs" --output "$result/trt16" \
  --conversion "$result/onnx-b1.json" --conversion "$result/build-b1.json"
```

## Preparation status and initial resource bounds

The reference and timing manifest digests match the published values. Unit tests use asymmetric CPU fixtures to catch RGB/BGR exchange, padded coordinate inversion, person-first top-k, score loss after NMS, reordered batch rows and non-finite outputs. Test the official model output and numerical parity independently on the pinned frame before relying on the adapter.

| Model/backend, B=1 | Full accuracy GPU time | Speed GPU time | VRAM | Disk planning bounds |
| --- | --- | --- | --- | --- |
| Swin-L PT16 | Pending smoke. 6,844 × warmed ms/image plus video decode and scoring | 331 forwards plus loading | FP32 parameters alone 0.88 GiB, activations pending | 2.83 GB checkpoint, up to ~0.25 GB JSONL |
| ViT-L PT16 | Pending smoke. Same basis | 331 forwards plus loading | FP32 parameters alone 1.36 GiB. One dense global-attention matrix uses 2.53 GiB in FP16 at 9,216 tokens and 16 heads | 2.93 GB checkpoint, up to ~0.82 GB JSONL |
| Swin-L TRT16 | Pending conversion and parity | Pending conversion and parity | Build/runtime pending, default tactic workspace cap 1 GiB | FP16 parameter payload ~0.44 GB, full ONNX and plan sizes pending |
| ViT-L TRT16 | Pending conversion and parity | Pending conversion and parity | Build/runtime pending. Batch 2 doubles the dense attention matrix | FP16 parameter payload ~0.70 GB, full ONNX and plan sizes pending |

The JSONL estimates use the cap and 120 bytes per detection row. ONNX CPU export also creates a temporary FP32 graph before FP16 conversion. CPU smoke, ONNX export, CUDA smoke and measured resource projections are pending.
