# Standard multiview pipeline installation

[English](README.md) / [日本語](README.ja.md) / [简体中文](README.zh-CN.md)

This guide covers development and the published standard scene pipeline for synchronized videos from 3–5 fixed cameras.
See [tennis_scene](../../src/tennis_scene/README.md) for input constraints and archives and [LICENSES.md](../../LICENSES.md#code-license-scope) for terms.

<a id="requirements"></a>

## Requirements

Linux x86-64 or WSL2 with Git, Bash, [uv](https://docs.astral.sh/uv/getting-started/installation/) and standard Linux tools. On Ubuntu install `git`, `coreutils` and `util-linux`. uv uses the Python pin in `.python-version`.

The requirements and measurements below apply to `scene`. The `dev-gpu` profile needs a compatible NVIDIA driver, and `dev-cpu` only needs the common tools above.

- An NVIDIA GPU. The tested configuration uses an **RTX 5060 Ti / 16 GB VRAM**. During the published sample run
  in an independent clone with a fresh venv, `nvidia-smi` measurements taken about every 5 seconds reached
  a **device-wide maximum of 4,928 MiB**. This includes the initial 1,215 MiB used by other processes;
  the first approximately 22 seconds and brief peaks between samples were not measured.
  The minimum VRAM needed on smaller GPUs has not been verified. The existing WSL2 host had a 24 GB host RAM limit;
  peak RAM usage was not measured. Run without sharing the GPU with other workloads.
- A compatible NVIDIA driver and **CUDA toolkit 13.x `nvcc`**. The historical sample run used
  Torch **2.14.1+cu130**, toolkit **13.0.88** and driver **610.88**. CUDA 13.x requires at least
  driver series 580; CUDA 13.0 GA requires Linux driver 580.65.06 or later
  ([NVIDIA's versioned release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#cuda-driver)).
  The “CUDA Version” shown by `nvidia-smi` does not confirm that the toolkit is installed. Also check `nvcc --version`.
  The extension build stops if the CUDA major versions of torch and the toolkit differ. Check the current Torch CUDA build with `spin doctor`.
- For the scene profile, install a CUDA-compatible host C++ compiler, Ninja and ffmpeg. On Ubuntu install `build-essential`, `ninja-build` and `ffmpeg`.
- The workspace used **about 20.87 GB (19.43 GiB)** of disk space, including the independent clone, venv,
  isolated uv/HF caches, weights, sample, CUDA build, component cache, scene and full-length visualization
  (about 19.94 GB when preparation finished). This excludes the CUDA toolkit, OS packages and the workspace
  for separately downloading third-party assets. Space requirements vary with caches and the number of runs;
  allow room for those and additional outputs. See the [installation verification record](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)
  for the measurement scope.

Asset checks, extension import and dispatch validation, and visualization run on the CPU. The standard pipeline runs on an NVIDIA GPU.

<a id="clone-and-sync"></a>

## Clone and choose a profile

```bash
git clone https://github.com/Motoki0705/tennis-lab.git
cd tennis-lab
```

Choose one profile from the repository root. `dev-cpu` installs CPU PyTorch and the development tools. `dev-gpu` installs CUDA PyTorch and checks the driver. `scene` also installs TensorRT, initializes the pinned submodules, builds the CUDA extensions, prepares the assets and engines, and runs preflight.

```bash
bash .spin/bootstrap.sh --profile dev-cpu
```

```bash
bash .spin/bootstrap.sh --profile dev-gpu
```

```bash
bash .spin/bootstrap.sh --profile scene --assets-from /absolute/path/to/user-acquired/ckpt
```

After placing the weights, the scene bootstrap builds and checks five TensorRT FP16 engines on the selected GPU. Allow several additional gigabytes under `ckpt/tensorrt/` for these locally generated files.
Reruns verify and reuse existing engines. See the [scene TensorRT configuration](../../src/tennis_scene/pipeline/README.md#tensorrt-fp16) to rebuild after a GPU or TensorRT change or to select PyTorch explicitly.
On the shared GPU, submit scene bootstrap through the [training queue](../../.agents/skills/training-queue/SKILL.md).

For `scene`, follow the [third-party acquisition steps](#third-party-acquisition). Place staged files under their `ckpt/`-relative paths below the directory passed to `--assets-from`. The [command reference](../../.spin/README.md) covers updates, diagnostics, NHT and operational units.

After setup use `.venv/bin/python -m spin …`. Running `uv run` without explicit groups can resynchronize a CPU environment with the default GPU groups.

<a id="dino-cuda-extension"></a>

## DINO CUDA extension

Scene setup checks the driver with `nvidia-smi` and the toolkit with `nvcc`. It reports the selected toolkit, compute capability and how they were determined. When multiple toolkits or GPU capabilities are detected, specify both as needed. `--cuda-home` and `--cuda-arch` take precedence over `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST`. The following values are an example for the RTX 5060 Ti. Check your GPU in [NVIDIA's compute capability list](https://developer.nvidia.com/cuda-gpus).

Select targets that cover every GPU reported by `nvidia-smi`. Compiled SASS runs on the same compute capability major and the same or a higher minor. Generic `+PTX` also covers newer capabilities through JIT. Both GPU profiles also require Torch to see at least one device. If `CUDA_VISIBLE_DEVICES` is empty, unset it or specify the intended device IDs.

Setup initializes DINO and dinov3 at their pinned commits. If either is already checked out at another commit or has local changes, save that work and follow the checkout command printed by setup.

```bash
bash .spin/bootstrap.sh --profile scene --assets-from /absolute/path/to/user-acquired/ckpt \
  --cuda-home /usr/local/cuda-13.0 --cuda-arch 12.0
```

Setup uses `scripts/build_dino_extension.sh`. A matching, verified build is reused. Changed build inputs use a new directory under `outputs/dino_extension/`. Validation imports the DINO extension and exercises its dispatch with CPU tensors.

In a new shell, load `.spin/scene.env` before preflight or pipeline execution. It sets `PYTHONPATH` to the extension directory and `TENNIS_LAB_DINO_EXTENSION` to the exact DINO binary.

<a id="required-assets"></a>

## Required assets

Place all assets as **real files** inside the repository. The path contract rejects symlinks outside the checkpoint root.
Preflight checks known weights and the sample against pinned SHA-256 values; it does not recompress or convert files,
or automatically switch to another release. The authoritative details on license scope are in
[third-party weights](../../LICENSES.md#third-party-weights) and [published artifacts](../../LICENSES.md#published-artifacts).

<!-- checkpoint-assets:start -->
| Asset | Destination (relative to `ckpt/`) | Source | License / terms |
| --- | --- | --- | --- |
| court | `court_detection/multiscale_depth3/b863df1f01f0.ckpt` | [Source](https://huggingface.co/Motoki098/tennis-lab-models) | DINOv3 License |
| ball | `ball_detection/i935-mixed-ft-s42-epoch09.ckpt` | [Source](https://huggingface.co/Motoki098/tennis-lab-models) | CC BY-NC 4.0 |
| rfdetr-l | `rfdetr/rf-detr-large-2026.pth` | [Source](https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth) | Apache-2.0 |
| rtmpose-x | `rtmpose/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth` | [Source](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth) | Research use (commercial use and redistribution terms unconfirmed) |
| hmr2 | `hmr2/epoch=10-step=25000.ckpt` | [Source](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) | HMR2 / MIT¹; separate SMPL terms apply |
| gvhmr | `gvhmr/gvhmr_siga24_release.ckpt` | [Source](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) | GVHMR non-commercial terms |
| body_model | `body_models/smplx/SMPLX_NEUTRAL.npz` | [Source](https://smpl-x.is.tue.mpg.de/) | SMPL-X Model License / registration and acceptance |
| aflink | `person_tracking/AFLink_epoch20.pth` | [Source](https://drive.google.com/file/d/1DFMUkL-dc-j8-fibcJIq-46Xoq_bFoO9/view) | AFLink weight terms unconfirmed |
| tracking_encoder | `player_association/person_vit_clip_reid.pth` | [Source](https://drive.google.com/file/d/1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7/view) | CLIP-ReID / MIT¹ |
| smpl_faces | `body_models/smplh/neutral/model.npz` | [Source](https://mano.is.tue.mpg.de/) | MANO / SMPL+H License / registration and acceptance |
| dinov3 | `dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | [Source](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) | DINOv3 License / application required |
| smpl_hmr2_mean_params | `body_models/gvhmr/smpl_mean_params.npz` | [Source](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/network/hmr2/configs/smpl_mean_params.npz) | GVHMR / SMPL / SMPL-X terms |
| smpl_smplx_to_smpl | `body_models/gvhmr/smplx2smpl_sparse.pt` | [Source](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smplx2smpl_sparse.pt) | GVHMR / SMPL / SMPL-X terms |
| smpl_smpl_coco17_regressor | `body_models/gvhmr/smpl_coco17_J_regressor.pt` | [Source](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smpl_coco17_J_regressor.pt) | GVHMR / SMPL / SMPL-X terms |
| smpl_smplx_verts437 | `body_models/gvhmr/smplx_verts437.pt` | [Source](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smplx_verts437.pt) | GVHMR / SMPL / SMPL-X terms |
| smpl_smpl_neutral_joint_regressor | `body_models/gvhmr/smpl_neutral_J_regressor.pt` | [Source](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt) | GVHMR / SMPL / SMPL-X terms |
<!-- checkpoint-assets:end -->

¹ These are the licenses stated for the upstream repository's code. Permission for the code is not treated
as a blanket grant of all rights to training data, body models or separately distributed weights.
AFLink remains in the standard path under a decision to continue using it with its terms unconfirmed.
The basis and constraints are in the [StrongSORT NOTICE](../../src/tasks/person_tracking/strongsort_NOTICE.md).

### Project weights and the published sample

Scene setup fetches the public detector weights and sample through the [weight acquisition CLI](../../src/utils/README.md#published-detector-weights) and [sample acquisition CLI](../../src/utils/README.md#published-multiview-sample). It verifies existing files in place.

The sample is `video_000/clip_000` from `Motoki098/tennis-lab-multiview-sample`:
1920×1080, 59.94006 fps, 1,010 frames and 3 cameras. It includes upscaling and letterboxing of cam0.
See the published dataset card for synchronization and provenance. Its terms are **CC BY-NC-ND 4.0**.
The videos, manifest and LICENSE are placed as follows.

<!-- sample-assets:start -->
| Destination | Source / terms |
| --- | --- |
| `data/samples/cam0.mp4` | [Published dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/cam1.mp4` | [Published dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/cam2.mp4` | [Published dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/clip.json` | [Published dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/LICENSE` | [Published dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
<!-- sample-assets:end -->

<a id="third-party-acquisition"></a>

### Third-party weights and body models

Before running staging commands that use `.venv/bin/python`, set up a development profile or start scene setup to create the environment. Scene setup verifies the third-party files against the catalog and copies them from the directory passed to `--assets-from`. Files already placed in `ckpt/` must match the same pins.

- **RF-DETR-L and RTMPose-X**: Download and verify the weights with the [submodules installer](../../src/submodules/README.md#rf-detr-l-と-rtmpose-x-の重みの取得).
  The `scene` profile installs the `rfdetr` extra.
- **HMR2 and GVHMR**: Download the two files in the table from the
  [official Drive](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) linked by the
  [official GVHMR INSTALL](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/docs/INSTALL.md).
  The GVHMR conda environment, YOLO and DPVO are not needed.
- **CLIP-ReID**: Select **ViT-CLIP-ReID / Market / model** in the
  [official README](https://github.com/Syliz517/CLIP-ReID/blob/eb1898b72c882875f478bebfc6d41644eece0a5d/README.md#trained-models-and-test-logs).
  The filename is `Market1501_clipreid_ViT-B-16_60.pth`. Place it at
  `ckpt/player_association/person_vit_clip_reid.pth` without changing its contents.
  The [verification record](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)
  documents that the official distribution and the previously used version are identical.
- **AFLink**: Download `AFLink_epoch20.pth` from the Drive link in the
  [official StrongSORT README](https://github.com/dyhBUPT/StrongSORT#datamodel-preparation).
  Its unconfirmed terms are described in the NOTICE above.
- **DINOv3 ViT-B/16**: Apply through [Meta's official site](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)
  and obtain `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`.
  The published court checkpoint includes the backbone, but **the current model construction also requires this standalone file**.
- **SMPL-X**: Register and accept the terms at the [official site](https://smpl-x.is.tue.mpg.de/),
  then place `SMPLX_NEUTRAL.npz` from the NPZ body models. The male/female SMPL-X models, SMPL itself
  and the SMPL-H PKL files are not needed for this standard run.
- **SMPL-H**: Register and accept the terms at [MANO / SMPL+H](https://mano.is.tue.mpg.de/),
  then obtain the Extended SMPL+H models for AMASS. Place the extracted `neutral/model.npz` at the location in the table.
  Visualization reads its mesh faces. Do not convert PKL to NPZ.
- **Five SMPL auxiliary assets**: Follow the canonical [src/submodules guide](../../src/submodules/README.md#smpl補助資産の取得)
  for acquisition, verification and placement. Obtain them from the pinned official GVHMR commit and
  use `install_smpl_assets` to place them at the table's destinations. This guide does not duplicate those steps.

For Google Drive folders, download only the relevant files and place them under the names in the table.
Models requiring registration or an application are not redistributed by this repository or supplied from other mirrors.

<a id="drive-quota"></a>

### GVHMR Drive download quota: diagnose and recover

Start with the official ViTPose-H and HMR2 files, keeping downloads outside `ckpt/` until verified:

```bash
export GVHMR_WEIGHTS="$PWD/outputs/gvhmr-weights"
mkdir -p "$GVHMR_WEIGHTS/vitpose" "$GVHMR_WEIGHTS/hmr2"
.venv/bin/python -m gdown 1sR8xZD9wrZczdDVo6zKscNLwvarIRhP5 -O "$GVHMR_WEIGHTS/vitpose/vitpose-h-multi-coco.pth"
.venv/bin/python -m gdown 1X5hvVqvqI9tvjUCb2oAlZxtgIKD9kvsc -O "$GVHMR_WEIGHTS/hmr2/epoch=10-step=25000.ckpt"
```

During a fresh installation on **2026-11-02 UTC**, both commands failed with
`Too many users have viewed or downloaded this file recently`. Direct downloads returned
HTTP 200 with an HTML page titled `Google Drive - Quota exceeded`, rather than checkpoint bytes.
This identifies an upstream download quota for those files; it does not establish a permanent broken link
or a pipeline model failure. HTTP 200 alone is not evidence of a successful download.
The following probe reads at most 8 KiB from each response without installing anything:

```bash
.venv/bin/python - <<'PY'
from urllib.error import HTTPError
from urllib.request import urlopen

for name, file_id in (
    ("vitpose", "1sR8xZD9wrZczdDVo6zKscNLwvarIRhP5"),
    ("hmr2", "1X5hvVqvqI9tvjUCb2oAlZxtgIKD9kvsc"),
):
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    try:
        response = urlopen(url, timeout=30)
    except HTTPError as error:
        response = error
    with response:
        prefix = response.read(8192).decode("utf-8", errors="replace")
        print(name, response.status, response.headers.get("Content-Type"))
        print("quota_exceeded:", "Google Drive - Quota exceeded" in prefix)
PY
```

If `quota_exceeded: True` appears, keep that diagnostic and stop repeating the same download.
Retry the official source after its temporary restriction clears, or use an identical copy you already
obtained under the upstream terms. Set `GVHMR_WEIGHTS` to that copy's root, preserving the
`vitpose/` and `hmr2/` paths from the commands above, then follow [verification and placement](#verify-gvhmr-weights).
For example: `export GVHMR_WEIGHTS=/absolute/path/to/user-acquired/ckpt`.

An optional, **user-selected** source is [camenduru/GVHMR](https://huggingface.co/camenduru/GVHMR/tree/main).
On **2026-11-14 UTC**, its two Git LFS objects' SHA-256 values matched the existing pins in
[installation_assets.py](../../src/tennis_scene/installation_assets.py); their sizes also matched
verified local copies and are pinned there. This metadata check does not replace checking downloaded bytes.
The mirror has no model card or license declaration, and permission from the rights holders to redistribute
these checkpoints has not been established. The upstream ViTPose code is Apache-2.0 and HMR2 code is MIT;
these code licenses do not settle all rights to weights, training data or SMPL content. Consult the
[upstream terms and attribution](../../LICENSES.md#third-party-weights) and use the mirror only if you
independently determine that your acquisition and use are permitted. Otherwise, keep to your already
lawfully acquired files or the official source. No authorized long-term alternative has been established;
the mirror's presence does not confirm the official Drive's stability or the mirror's future availability.
If you choose this source, download only these two files to the staging root, then verify them below:

```bash
.venv/bin/python - <<'PY'
import os
from huggingface_hub import hf_hub_download
from src.tennis_scene.installation_assets import INSTALLATION_ASSETS, LEGACY_PEOPLE_ASSETS

for asset in (*INSTALLATION_ASSETS, *LEGACY_PEOPLE_ASSETS):
    if asset.name in {"vitpose", "hmr2"}:
        hf_hub_download("camenduru/GVHMR", asset.filename, revision="main",
                        local_dir=os.environ["GVHMR_WEIGHTS"])
PY
```

<a id="verify-gvhmr-weights"></a>

### Verify and place acquired ViTPose-H and HMR2 files

Put HMR2 and the other assets in the table under the staging directory or `ckpt/`. [Scene setup](#clone-and-sync) verifies the sizes and SHA-256 digests and preserves existing matching files. For an explicit ViTPose-H run, place its weights at `ckpt/vitpose/vitpose-h-multi-coco.pth` and run [preflight](#preflight) with `people_models.pose=vitpose-h` to verify them.

<a id="preflight"></a>

## Preflight

```bash
source .spin/scene.env
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m src.tennis_scene.scripts.preflight event_detection.method=rule hydra.run.dir=. hydra/job_logging=disabled hydra/hydra_logging=disabled
```

Require `status: ok` and exit code 0. Missing files, content mismatches, read failures and extension incompatibilities
are **reported together** in JSON; any failure produces exit code 1. Explicitly fix the acquired files and rerun.
Unsafe asset paths (including symlinks escaping a declared root) appear as `invalid_path` alongside other failures;
their targets are not opened or hashed. The normal pipeline still rejects these paths. Full runtime validation is
marked unavailable until they are repaired. If the configuration structure or roots prevent a safe inventory,
JSON reports `pipeline_configuration` and explains that limitation instead of claiming the assets were checked.
The check covers every asset from `enabled_model_assets()`, DINOv3 source and standalone weights,
SMPL-H and the regressor for visualization, and input videos (plus the manifest and LICENSE for the published sample).
Selecting DINO also checks the DINO source and extension.
It does not download files, substitute models, run inference or use the GPU. Source checks verify that required files exist.
This is a check for installing the published standard path listed above, rather than a general command for evaluating other model weights.
Resolve every failure before starting the pipeline.

<a id="run-the-sample"></a>

## Run the sample

```bash
source .spin/scene.env
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m src.tennis_scene.scripts.run_pipeline \
  output_directory=tennis_scene/generate/clean_install output_name=scene \
  cache.directory=tennis_scene/cache/clean_install event_detection.method=rule
```

On this repository's shared GPU, run through the [training queue](../../.agents/skills/training-queue/SKILL.md).
In the clean installation verification on the RTX 5060 Ti, the time from pipeline start to saving the scene was
**30 minutes 27 seconds** ([measurement record](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)).
This is a reference measurement for one clip of the published sample. It excludes queue waiting, process startup,
asset acquisition, building and visualization.

The run saves `scene.npz` and `scene.metadata.json` under
`outputs/tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/`.
For this rule-based run, check that the metadata has `scene_schema_version=3` and `status=ok`.
Also use the canonical reader to check masks, reason codes and coordinate systems.

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python - <<'PY'
from pathlib import Path
from src.tennis_scene.archive import load_scene_result
scene = load_scene_result(Path('outputs/tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/scene.npz'))
assert scene.metadata['scene_schema_version'] == 3 and scene.metadata['status'] == 'ok'
assert scene.num_frames == 1010
print(scene.num_frames, scene.fps, scene.metadata['camera_ids'])
PY
```

The output cache belongs to this input, configuration and code. Use a fresh clone and empty output locations
for a new installation verification. Completion confirms that processing and storage contracts hold;
it does not guarantee 3D accuracy against ground truth. Compared with an earlier run using the same inputs
and inference code, the numbers of valid ball 3D and player root/SMPL frames differed.
The cause is unresolved; this verification does not guarantee byte-identical outputs.
See the measurement record above for details.

<a id="visualize"></a>

## Visualize

Check that `ffmpeg -version` succeeds, then render using SMPL-H and the regressor from the same checkpoint root.

```bash
CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg .venv/bin/python -m src.tennis_scene.scripts.visualization \
  input=tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/scene.npz \
  output=tennis_scene/visualize/clean_install/scene.mp4 \
  style.player_representation=smpl
```

Play the MP4 and check the court, both players, the ball and missing intervals.
CPU rendering in the clean installation verification took **6 minutes 3 seconds** (timed by the parent session,
including startup) and produced a 1200×800 MP4 with 1,010 frames lasting about 16.85 seconds.
The parent session checked the frame at 9 seconds and confirmed that the court, both players' SMPL meshes,
the ball and the minimap were rendered. See the [review UI](../../src/tennis_scene/visualization/review/README.md)
for comparison with each component's inputs.

<a id="rehearse-clean-install"></a>

## Rehearse a clean install

[scripts/prepare_clean_install.py](../../scripts/prepare_clean_install.py) calls the same scene bootstrap in an independent clone with its own venv and caches. It records the steps, engine preparation log, verified copy receipts, preflight and disk usage in `preparation.json`.

```bash
python3 scripts/prepare_clean_install.py \
  --workspace /absolute/path/to/new-clean-install \
  --repository https://github.com/Motoki0705/tennis-lab.git --revision <commit> \
  --local-checkpoint-root /absolute/path/to/user-acquired/ckpt \
  --cuda-home /usr/local/cuda-13.0 --cuda-arch 12.0
```

To test an unpublished branch, specify `--repository /absolute/path/to/worktree` and its commit.
The script uses `git clone --no-local`, so even git objects are not shared with the source checkout.
An existing workspace is rejected. When engine preparation and preflight succeed, the status becomes `ready_for_gpu`
and the script **stops before scene reconstruction**. The parent submits the generated `run_pipeline.sh` to the training queue
and runs `visualize.sh` after it finishes. Add GPU elapsed time, peak VRAM, scene checks and video review
results to the subsequent execution record.

The [verification record from 2026-10-21](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)
confirms **12 minutes 41 seconds** of CPU preparation, followed by GPU completion through the queue,
scene checks with the canonical reader and CPU visualization of the new scene.
This verification cloned the local worktree above rather than GitHub, using `git clone --no-local` and a pinned commit.
Third-party assets requiring registration or an application were verified copies of files already acquired by the user.
The timing excludes new registration, manual acquisition, CUDA toolkit installation and OS setup.
