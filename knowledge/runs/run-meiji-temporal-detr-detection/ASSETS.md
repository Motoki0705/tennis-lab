# Temporal detector assets

Public assets checked on 2026-12-02 JST for [#2707](https://github.com/Motoki0705/tennis-lab/issues/2707). `taq_motr.py` and `memotr.py` pin the full upstream commit, checkpoint SHA-256 and config SHA-256. Both check the pins before importing upstream or deserializing weights. Save the upstream checkouts and checkpoints in worktree outputs.

| Model ID | Official checkpoint and evaluation configuration | Training and class scope |
| --- | --- | --- |
| `taq-motr-mix` | `TAQ_MOTR_SportMOT.pth`, 197,522,218 bytes. Use `configs/sportsmot_train.yaml` at the pinned revision. The guide names `configs/sportsmot_mix.yaml`, which is absent from that revision. The published checkpoint is a bare state dict and matches all 854 keys and shapes of the evaluation config. The Mix training config and the exact settings of the reported test result remain unverified. [Official source](https://github.com/Magicmiya/TAQ-MOTR/tree/6e0ca861d7bce643139cd15bf6180c7312ea7e60) · [Quick start](https://github.com/Magicmiya/TAQ-MOTR/blob/6e0ca861d7bce643139cd15bf6180c7312ea7e60/doc/QUICK_START.md#3-main-configs) · [Checkpoint](https://drive.google.com/file/d/16OcPjhkYBHwov7IPZEIjZ2hM2nUoy9Zj/view) | PResNet-50vd and RT-DETRv2 hybrid encoder, 49,158,979 parameters. COCO initialization, then SportsMOT train+val and CrowdHuman train+val per the Mix guide. One person class learned from both on-court athletes and general people. [Paper](https://arxiv.org/html/2611.05205v2) |
| `memotr` | `memotr_sportsmot.pth`, 603,494,516 bytes. Use `outputs/memotr_sportsmot/train/config.yaml` at the pinned revision. The `model` state dict matches all 636 keys and shapes. [Official source](https://github.com/MCG-NJU/MeMOTR/tree/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80) · [Checkpoint](https://drive.google.com/file/d/1sZkOi9r5WXk7uopUXQoF0H0t9o5VjUmw/view) | ResNet-50 and DAB-Deformable-DETR, 50,356,878 parameters. COCO initialization, then 28 epochs on SportsMOT train. The one class represents annotated on-court players. [Paper, Appendix D](https://arxiv.org/html/2307.15700v3#A4) |

The two repositories specify MIT for their software. Their official Drive files were downloadable anonymously. Explicit checkpoint terms for evaluation, internal research and redistribution remain unknown. SportsMOT lists CC BY-NC 4.0 and competition use conditions. CrowdHuman restricts its images to noncommercial research and education and prohibits image redistribution. Weight terms and human authorization govern the GPU runs for this issue. [TAQ-MOTR license](https://github.com/Magicmiya/TAQ-MOTR/blob/6e0ca861d7bce643139cd15bf6180c7312ea7e60/LICENSE) · [MeMOTR license](https://github.com/MCG-NJU/MeMOTR/blob/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80/LICENSE) · [SportsMOT terms](https://github.com/MCG-NJU/SportsMOT/blob/main/README.md#license) · [CrowdHuman terms](https://www.crowdhuman.org/download.html)

## Unavailable official implementations

- **ARUDet.** The paper describes a past-frame FIFO, active temporal retrieval and a box uncertainty head. Its Data availability section promises a code release. The publisher page, PMC full text and supplement metadata, author and repository searches, Hugging Face and Papers with Code did not yield an official source/config or person checkpoint. PT16 and TRT16 remain unavailable. [Publisher](https://www.nature.com/articles/s41598-026-55746-9) · [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13469373/)
- **MotionDETR.** The publisher preview describes flow-guided fusion, probabilistic boxes and ByteTrack association. Full Code/Data availability and supplement contents were inaccessible in the public preview. DOI and author searches, GitHub, Hugging Face and Papers with Code did not yield an official source/config or person checkpoint. PT16 and TRT16 remain unavailable. [DOI](https://doi.org/10.1016/j.patcog.2026.114494) · [Publisher preview](https://www.sciencedirect.com/science/article/pii/S0031320326014585)

## Decoding and state

| Contract | TAQ-MOTR Mix | MeMOTR |
| --- | --- | --- |
| Frame preprocessing | RGB in `[0,1]`, short side 768, long side at most 1536, dimensions rounded down to multiples of 32. A 1080×1920 frame gives 768×1344. | RGB, ImageNet mean/std, short side 800, long side at most 1536. A 1080×1920 frame gives 800×1422. |
| Causal state | 200 detection queries plus carried queries. HQG uses current-frame features, eligible track state and 32 learned tokens. `qpn_interact_max_state` defaults to `1`. `-1` removes the HQG track input, with downstream query propagation still active. | 300 detection queries plus carried queries. Each ID carries short-term output and long-term EMA features. `long_memory_lambda` defaults to `0.01`. The official config disables motion extrapolation. |
| Raw output | Decoder `main_outputs` and `meta.query_nums`, before life-cycle assignment. [Decoder and call site](https://github.com/Magicmiya/TAQ-MOTR/blob/6e0ca861d7bce643139cd15bf6180c7312ea7e60/module/taq_motr.py#L97-L106) | `forward()` logits, boxes and query mask, before `RuntimeTracker.update()`. [Decoder and call site](https://github.com/MCG-NJU/MeMOTR/blob/eb7a177b9cbcb89742ec69b2545ab3af2ea31a80/submit_engine.py#L58-L98) |
| Native output | Birth `≥0.80`, tracking `≥0.50`, newborn sudden death `<0.30`, expiry after 30 missing steps, LOST recovery enabled through its configured window of 30 steps. The exporter requires active state, score `≥0.50` and area `≥100 px²`. | Birth `≥0.50`, tracking `≥0.50`, memory update `>0.50`, expiry after 30 missing steps. The exporter requires score `>0.50` and area `>100 px²`. |
| Link to raw output | Carry the decoder slot through the eval `matched_idx` field. The lifecycle writes the detection slot when it recovers or creates an ID. Restore the original metadata for carried rows. | Preserve the incoming ID order and use the official tracker’s birth predicate and birth order to link the returned IDs to slots. |

`sequence_contract.py` defines both streams. They use unclipped original-pixel `xyxy`, with ranges derived from each decoder's normalized `cxcywh` predictions. A box can cross the image boundary. The raw stream includes all unmasked detection and track queries before thresholds. Native output rows refer to those same-frame rows by `raw_index`. Each `reset(SeriesKey(clip_id, camera_id))` clears state and the ID counter. Each `step()` immediately emits the current frame, `flush()` returns an empty list, and stride belongs to the caller. Supply the effective input FPS to `load_detector` so `describe()` reports frame and second units, including about 0.50 s at 59.94 FPS and 1.00 s at 29.97 FPS for a 30-step lifetime.

## Environment and checks

From the worktree root, create a dedicated venv with [setup_env.sh](setup_env.sh). It reads packages from the checkout's shared `.venv` and installs `bytecode==0.16.2` in the dedicated environment. The checked stack is CPython 3.11.15, Torch `2.13.0+cu130`, TorchVision `0.28.0+cu130`, OpenCV 5.0.0 and CUDA Toolkit 13.0.88. Use one upstream model family per process because the checkouts use names such as `utils` and `data`.

```bash
run_dir=knowledge/runs/run-meiji-temporal-detr-detection
asset_dir=outputs/asset-audit
bash "$run_dir/setup_env.sh" "$asset_dir/temporal-adapter-venv"
export PYTHONPATH="$PWD:$PWD/$run_dir"
CUDA_VISIBLE_DEVICES='' "$asset_dir/temporal-adapter-venv/bin/python" -m pytest -o addopts='' -q -ra "$run_dir"
```

TAQ calls the pinned resize calculation and application directly to handle the TorchVision 0.28 dispatch hooks. MeMOTR uses the pinned sequence image processor. Its constructor uses `weights=None` for ResNet-50 because the strict-loaded checkpoint supplies all backbone tensors. Both CPU adapters use the upstream PyTorch MSDA reference explicitly. The CPU parity test uses the native TAQ inference driver with an in-memory prefetch substitute, and the native MeMOTR submitter with lossless PNGs and a pre-serialization capture. This retains the real MeMOTR score before the MOT text exporter substitutes a constant.

With the pinned assets and Meiji media available, run the opt-in parity test for each value of `model_id` in a new process. The receipt includes the media SHA-256, current source files, adapter pins, frame IDs, track IDs and differences. The test uses frames 0–2 of `video_000/clip_003` cam0 and repeats that sequence after a reset.

```bash
export TEMPORAL_DETR_ASSETS="$(realpath "$asset_dir")"
export TEMPORAL_DETR_CPU_MEDIA="$PWD/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v1/videos/video_000/clips/clip_003/media/cam0.mp4"
export TEMPORAL_DETR_CPU_MODEL="$model_id"
export TEMPORAL_DETR_CPU_RECEIPT="$PWD/$asset_dir/$model_id-adapter-parity.json"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  "$asset_dir/temporal-adapter-venv/bin/python" -m pytest -o addopts='' -q -ra "$run_dir/test_temporal_upstream.py"
```

## PT16 and TRT16

For CUDA PT16, set `TENNIS_LAB_DINO_EXTENSION` to the verified absolute DINO binary path. `msda.py` holds its hash. The native sampler uses FP32 because the released extension dispatches floating types without FP16. Encoder and decoder compute use CUDA FP16 autocast, with FP32 sampling, query updates and lifecycle. The experiment uses head width 32 and the pinned extension's native entrypoints. The binary contains `sm_120` code and passed the CPU ABI preflight. `TEMPORAL_DETR_TEST_CUDA=1` enables the CUDA sampling test when it is run on an authorized queue job. [Existing DINO export and plugin work](../run-i2304-dino-tensorrt/README.md)

Use the following as a queue job payload after weight use is approved. Run it once per `model_id` with the environment exports above, the pinned MSDA path and the queue-assigned CUDA visibility. It checks the sampler, exercises six sequential frames and records the model's memory peaks.

```bash
TEMPORAL_DETR_TEST_CUDA=1 "$asset_dir/temporal-adapter-venv/bin/python" \
  -m pytest -o addopts='' -q "$run_dir/test_temporal_adapters.py::test_cuda_msda_sampling_under_pt16"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  "$asset_dir/temporal-adapter-venv/bin/python" -B - "$model_id" <<'PY'
from importlib import import_module
import os
from pathlib import Path
import sys

import cv2
import torch
from sequence_contract import SeriesKey

models = {
    "taq-motr-mix": ("taq_motr", "TAQ-MOTR", "TAQ_MOTR_SportMOT.pth"),
    "memotr": ("memotr", "MeMOTR", "memotr_sportsmot.pth"),
}
name, source, weight = models[sys.argv[1]]
assets = Path(os.environ["TEMPORAL_DETR_ASSETS"])
cv2.setNumThreads(1)
torch.set_num_threads(4)
torch.cuda.reset_peak_memory_stats()
video = cv2.VideoCapture(os.environ["TEMPORAL_DETR_CPU_MEDIA"])
try:
    model = import_module(name).load_detector(
        upstream=assets / source, weights=assets / "checkpoints" / weight,
        input_fps=video.get(cv2.CAP_PROP_FPS), backend="pt16", device="cuda",
    )
    model.reset(SeriesKey("video_000/clip_003", "cam0"))
    for source_frame in range(6):
        ok, frame = video.read()
        if not ok:
            raise RuntimeError(f"Missing source frame {source_frame}")
        (out,) = model.step(frame, source_frame)
        print(source_frame, len(out.raw.scores), len(out.tracks.track_ids))
    torch.cuda.synchronize()
    print(model.describe())
    print(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
finally:
    video.release()
PY
```

For TRT16, start with a one-frame, fixed H/W graph and compare GridSample against NVIDIA's MSDA plugin. Expose the track query, mask and learned memory tensors as inputs and outputs. Exercise an empty state, active states of different sizes, resets and recovery over the same continuous frames. Keep the native host ID/lifecycle work in the timing boundary. An engine with learned state updates running in PyTorch is a hybrid condition. [TensorRT MSDA plugin](https://github.com/NVIDIA/TensorRT/tree/release/10.14/plugin/multiscaleDeformableAttnPlugin)
