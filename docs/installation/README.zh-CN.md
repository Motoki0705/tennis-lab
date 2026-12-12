# 标准多视角处理流程安装指南

[English](README.md) / [日本語](README.ja.md) / [简体中文](README.zh-CN.md)

本指南涵盖开发环境，以及使用 3–5 台固定摄像机拍摄的同步视频的公开标准场景流程。
输入限制和存储格式见 [tennis_scene](../../src/tennis_scene/README.md)，使用条款和署名见 [LICENSES.zh-CN.md](../../LICENSES.zh-CN.md#code-license-scope)。

<a id="requirements"></a>

## 环境要求

请在 Linux x86-64 或 WSL2 上准备 Git、Bash、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和标准 Linux 工具。Ubuntu 可安装 `git`、`coreutils` 和 `util-linux`。uv 使用 `.python-version` 中固定的 Python 版本。

以下要求和实测值适用于 `scene`。`dev-gpu` 需要兼容的 NVIDIA 驱动，`dev-cpu` 只需要上述通用工具。

- NVIDIA GPU。已验证的配置为 **RTX 5060 Ti / 16 GB 显存**。在独立克隆和新建虚拟环境中运行公开示例时，
  约每 5 秒通过 `nvidia-smi` 测量一次，记录到的**整卡显存使用量最高为 4,928 MiB**。
  该数值包括运行前其他进程已占用的 1,215 MiB；开始后约 22 秒内的使用量及采样间隔内的瞬时峰值未被测量。
  尚未验证显存更小的 GPU 所需的最低容量。验证使用现有的 WSL2 主机，其主机内存上限为 24 GB，内存峰值未测量。
  运行时请勿与其他任务共用 GPU。
- 兼容的 NVIDIA 驱动程序及 **CUDA toolkit 13.x 的 `nvcc`**。历史示例运行使用
  Torch **2.14.1+cu130**、toolkit **13.0.88** 和驱动程序 **610.88**。CUDA 13.x 要求驱动程序至少为 580 系列；
  CUDA 13.0 GA 要求 Linux 驱动程序为 580.65.06 或更高版本
  （[NVIDIA 对应版本的发行说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#cuda-driver)）。
  `nvidia-smi` 显示的“CUDA Version”不能证明 toolkit 已安装，还需检查 `nvcc --version`。
  如果 torch 与 toolkit 的 CUDA 主版本不同，扩展构建会停止。请用 `spin doctor` 检查当前 Torch 的 CUDA 版本。
- 场景配置需要兼容 CUDA 的主机 C++ 编译器、Ninja 和 ffmpeg。Ubuntu 可安装 `build-essential`、`ninja-build` 和 `ffmpeg`。
- 工作目录占用了**约 20.87 GB（19.43 GiB）**磁盘空间，包含独立克隆、虚拟环境、隔离的 uv/HF 缓存、权重、
  示例、CUDA 构建文件、组件缓存、场景和完整时长的可视化视频（准备完成时约为 19.94 GB）。
  此数值不包含 CUDA toolkit、操作系统软件包和单独下载第三方资产的工作目录。
  所需空间会随缓存和运行次数变化，请为这些内容及额外输出预留空间。
  测量范围见[安装验证记录](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)。

资产检查、扩展导入和调用分派检查以及可视化均在 CPU 上执行。标准流程使用 NVIDIA GPU 运行。

<a id="clone-and-sync"></a>

## 克隆仓库并选择用途

```bash
git clone https://github.com/Motoki0705/tennis-lab.git
cd tennis-lab
```

在仓库根目录选择一种配置。`dev-cpu` 安装 CPU 版 PyTorch 和开发工具。`dev-gpu` 安装 CUDA 版 PyTorch 并检查驱动。`scene` 还会安装 TensorRT，初始化固定版本的子模块，构建 CUDA 扩展，准备资产和引擎并运行预检。

```bash
bash .spin/bootstrap.sh --profile dev-cpu
```

```bash
bash .spin/bootstrap.sh --profile dev-gpu
```

```bash
bash .spin/bootstrap.sh --profile scene --assets-from /absolute/path/to/user-acquired/ckpt
```

权重就位后，场景引导会在选定的 GPU 上构建并检查五个人物模型的 TensorRT FP16 引擎。这些文件在本地生成，`ckpt/tensorrt/` 需要额外数 GB 空间。
重新运行时会校验并复用已有引擎。更换 GPU 或 TensorRT 版本后的重建流程，以及如何显式选用 PyTorch，见[场景 TensorRT 配置](../../src/tennis_scene/pipeline/README.md#tensorrt-fp16)。
使用共享 GPU 时，请通过[训练队列](../../.agents/skills/training-queue/SKILL.md)运行场景引导。

配置 `scene` 时，按照[第三方资产获取步骤](#third-party-acquisition)，在传给 `--assets-from` 的目录中按相对于 `ckpt/` 的路径放置文件。[命令参考](../../.spin/README.md)介绍了更新、诊断、NHT 和运维单元。

安装后请使用 `.venv/bin/python -m spin …`。未指定依赖组的 `uv run` 会同步默认 GPU 组，可能将 CPU 环境切回 GPU 版 PyTorch。

<a id="dino-cuda-extension"></a>

## DINO CUDA 扩展

场景配置使用 `nvidia-smi` 检查驱动，使用 `nvcc` 检查工具链，并显示选定的工具链和计算能力及其依据。当有多个候选工具链或 GPU 的计算能力不同时，请按需显式指定。`--cuda-home` 和 `--cuda-arch` 优先于 `CUDA_HOME` 和 `TORCH_CUDA_ARCH_LIST`。下例适用于 RTX 5060 Ti。可在 [NVIDIA 列表](https://developer.nvidia.com/cuda-gpus)中查询所用 GPU 的计算能力。

请确保目标架构覆盖 `nvidia-smi` 列出的所有 GPU。编译后的 SASS 可在计算能力主版本相同且次版本相同或更高的 GPU 上运行。通用 `+PTX` 还可以通过 JIT 覆盖更高的计算能力。两个 GPU 配置均要求 Torch 能看到至少一个设备。如果 `CUDA_VISIBLE_DEVICES` 为空，请取消设置或指定所需设备的 ID。

配置会按固定提交初始化 DINO 和 dinov3。如果已有检出指向其他提交或存在本地修改，请保存工作，再按配置命令输出的检出指令操作。

```bash
bash .spin/bootstrap.sh --profile scene --assets-from /absolute/path/to/user-acquired/ckpt \
  --cuda-home /usr/local/cuda-13.0 --cuda-arch 12.0
```

配置会调用 `scripts/build_dino_extension.sh` 并复用匹配且已验证的构建。构建输入变化时，结果写入 `outputs/dino_extension/` 下的新目录。验证会导入两个扩展，并使用 CPU 张量检查 DINO 的调用分派。

在新的 shell 中先加载 `.spin/scene.env`，再运行预检或处理流程。该文件将 `PYTHONPATH` 设为扩展目录，并通过 `TENNIS_LAB_DINO_EXTENSION` 指定实际使用的 DINO 二进制文件。

<a id="required-assets"></a>

## 所需资产

所有资产均须以**实际文件**存放在仓库内。路径约定会拒绝指向检查点根目录以外的符号链接。
预检会将已知权重和示例与固定的 SHA-256 值进行比对，不会重新压缩、转换文件或自动切换到其他发行版本。
许可证适用范围的权威说明见[第三方权重](../../LICENSES.zh-CN.md#third-party-weights)和
[公开发布内容](../../LICENSES.zh-CN.md#published-artifacts)。

<!-- checkpoint-assets:start -->
| 资产 | 保存位置（相对于 `ckpt/`） | 下载来源 | 许可证 / 条款 |
| --- | --- | --- | --- |
| court | `court_detection/multiscale_depth3/b863df1f01f0.ckpt` | [下载来源](https://huggingface.co/Motoki098/tennis-lab-models) | DINOv3 License |
| ball | `ball_detection/i935-mixed-ft-s42-epoch09.ckpt` | [下载来源](https://huggingface.co/Motoki098/tennis-lab-models) | CC BY-NC 4.0 |
| rfdetr-l | `rfdetr/rf-detr-large-2026.pth` | [下载来源](https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth) | Apache-2.0 |
| rtmpose-x | `rtmpose/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth` | [下载来源](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth) | 研究用途（商业使用和再分发条款尚未核实） |
| hmr2 | `hmr2/epoch=10-step=25000.ckpt` | [下载来源](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) | HMR2 / MIT¹；SMPL 条款另行适用 |
| gvhmr | `gvhmr/gvhmr_siga24_release.ckpt` | [下载来源](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) | GVHMR 非商业用途条款 |
| body_model | `body_models/smplx/SMPLX_NEUTRAL.npz` | [下载来源](https://smpl-x.is.tue.mpg.de/) | SMPL-X Model License / 注册并同意条款 |
| aflink | `person_tracking/AFLink_epoch20.pth` | [下载来源](https://drive.google.com/file/d/1DFMUkL-dc-j8-fibcJIq-46Xoq_bFoO9/view) | AFLink 权重条款尚未核实 |
| tracking_encoder | `player_association/person_vit_clip_reid.pth` | [下载来源](https://drive.google.com/file/d/1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7/view) | CLIP-ReID / MIT¹ |
| smpl_faces | `body_models/smplh/neutral/model.npz` | [下载来源](https://mano.is.tue.mpg.de/) | MANO / SMPL+H License / 注册并同意条款 |
| dinov3 | `dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | [下载来源](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) | DINOv3 License / 需提交申请 |
| smpl_hmr2_mean_params | `body_models/gvhmr/smpl_mean_params.npz` | [下载来源](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/network/hmr2/configs/smpl_mean_params.npz) | GVHMR / SMPL / SMPL-X 条款 |
| smpl_smplx_to_smpl | `body_models/gvhmr/smplx2smpl_sparse.pt` | [下载来源](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smplx2smpl_sparse.pt) | GVHMR / SMPL / SMPL-X 条款 |
| smpl_smpl_coco17_regressor | `body_models/gvhmr/smpl_coco17_J_regressor.pt` | [下载来源](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smpl_coco17_J_regressor.pt) | GVHMR / SMPL / SMPL-X 条款 |
| smpl_smplx_verts437 | `body_models/gvhmr/smplx_verts437.pt` | [下载来源](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smplx_verts437.pt) | GVHMR / SMPL / SMPL-X 条款 |
| smpl_smpl_neutral_joint_regressor | `body_models/gvhmr/smpl_neutral_J_regressor.pt` | [下载来源](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt) | GVHMR / SMPL / SMPL-X 条款 |
<!-- checkpoint-assets:end -->

¹ 这些是上游仓库为其代码声明的许可证。代码许可不应被视为对训练数据、人体模型或单独发布的权重
所涉及全部权利的一揽子授权。按照当前决定，AFLink 在使用条款尚未核实的情况下继续用于标准流程。
依据和限制见 [StrongSORT NOTICE](../../src/tasks/person_tracking/strongsort_NOTICE.md)。

### 项目权重和公开示例

场景配置使用[公开权重下载 CLI](../../src/utils/README.md#published-detector-weights)和[公开示例下载 CLI](../../src/utils/README.md#published-multiview-sample)获取项目公开的资产。已存在的文件会就地校验。

示例为 `Motoki098/tennis-lab-multiview-sample` 中的 `video_000/clip_000`：
1920×1080、59.94006 fps、1,010 帧、3 台摄像机，其中 cam0 经过放大和加黑边处理。
同步方式和数据来源见公开数据集说明页。使用条款为 **CC BY-NC-ND 4.0**。
视频、清单文件和 LICENSE 的存放位置如下。

<!-- sample-assets:start -->
| 保存位置 | 下载来源 / 条款 |
| --- | --- |
| `data/samples/cam0.mp4` | [公开数据集](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/cam1.mp4` | [公开数据集](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/cam2.mp4` | [公开数据集](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/clip.json` | [公开数据集](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/LICENSE` | [公开数据集](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
<!-- sample-assets:end -->

<a id="third-party-acquisition"></a>

### 第三方权重和人体模型

在执行使用 `.venv/bin/python` 的获取命令前，先通过开发配置或启动场景配置创建虚拟环境。场景配置根据目录清单校验第三方文件，并从传给 `--assets-from` 的目录复制。已置于 `ckpt/` 的文件也必须通过同一校验。

- 使用 [submodules 安装命令](../../src/submodules/README.md#rf-detr-l-と-rtmpose-x-の重みの取得)下载并验证 **RF-DETR-L 和 RTMPose-X** 的权重。
  `scene` 配置会安装 `rfdetr` extra。
- 从 [GVHMR 官方安装说明](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/docs/INSTALL.md)
  提供的[官方 Drive](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) 下载表中的 **HMR2 和 GVHMR** 两个文件。
  不需要 GVHMR 的 conda 环境、YOLO 或 DPVO。
- **CLIP-ReID**：在[官方 README](https://github.com/Syliz517/CLIP-ReID/blob/eb1898b72c882875f478bebfc6d41644eece0a5d/README.md#trained-models-and-test-logs)
  中选择 **ViT-CLIP-ReID / Market / model**。文件名为 `Market1501_clipreid_ViT-B-16_60.pth`。
  请保持内容不变，将其存放到 `ckpt/player_association/person_vit_clip_reid.pth`。
  官方发布文件与此前使用的版本内容相同，详见[验证记录](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)。
- **AFLink**：从 [StrongSORT 官方 README](https://github.com/dyhBUPT/StrongSORT#datamodel-preparation)
  提供的 Drive 链接下载 `AFLink_epoch20.pth`。其条款尚未核实，详见上述 NOTICE。
- **DINOv3 ViT-B/16**：通过 [Meta 官方网站](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)
  提交申请，获取 `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`。
  公开的球场检查点已包含骨干网络，但**当前的模型构建仍需要这个独立文件**。
- **SMPL-X**：在[官方网站](https://smpl-x.is.tue.mpg.de/)注册并同意条款后，从 NPZ 格式的人体模型中取出
  `SMPLX_NEUTRAL.npz` 并存放到指定位置。本次标准运行不需要男性或女性 SMPL-X 模型、SMPL 本体或 SMPL-H 的 PKL 文件。
- **SMPL-H**：在 [MANO / SMPL+H](https://mano.is.tue.mpg.de/) 注册并同意条款后，获取用于 AMASS 的 Extended SMPL+H 模型。
  将解压后的 `neutral/model.npz` 存放到表中位置。可视化会读取其中的网格面信息。请勿将 PKL 转换为 NPZ。
- **五项 SMPL 辅助文件**：获取、校验和存放步骤以 [src/submodules 指南](../../src/submodules/README.md#smpl補助資産の取得)为准。
  请从官方 GVHMR 的固定提交获取文件，并通过 `install_smpl_assets` 存放到表中位置。本文不重复这些步骤。

对于 Google Drive 文件夹，请仅下载其中所需的文件，并按表中的名称存放。
需要注册或申请才能获取的模型不会由本仓库重新分发，也不会通过其他镜像提供。

<a id="drive-quota"></a>

### GVHMR 的 Drive 下载配额超限：诊断与恢复

先获取官方的 ViTPose-H 和 HMR2 文件。验证完成前，将下载文件保存在 `ckpt/` 之外：

```bash
export GVHMR_WEIGHTS="$PWD/outputs/gvhmr-weights"
mkdir -p "$GVHMR_WEIGHTS/vitpose" "$GVHMR_WEIGHTS/hmr2"
.venv/bin/python -m gdown 1sR8xZD9wrZczdDVo6zKscNLwvarIRhP5 -O "$GVHMR_WEIGHTS/vitpose/vitpose-h-multi-coco.pth"
.venv/bin/python -m gdown 1X5hvVqvqI9tvjUCb2oAlZxtgIKD9kvsc -O "$GVHMR_WEIGHTS/hmr2/epoch=10-step=25000.ckpt"
```

在 **2026-11-02 UTC** 的全新安装中，两条命令均失败，并显示
`Too many users have viewed or downloaded this file recently`。直接下载也返回了 HTTP 200，
但内容是标题为 `Google Drive - Quota exceeded` 的 HTML 页面，而非 checkpoint 的字节。
这表明目标文件触发了上游下载配额限制，不能据此断定链接永久失效或 pipeline 模型有问题。
仅凭 HTTP 200 不能判断下载成功。以下检查最多读取每个响应的前 8 KiB，不会安装文件：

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

如果出现 `quota_exceeded: True`，请保留诊断信息并停止重复下载。
可以等待官方临时限制解除后重试，或使用之前按照上游条款获取的相同文件。
将 `GVHMR_WEIGHTS` 设置为已获取文件的根目录，保留上述命令中的 `vitpose/` 和 `hmr2/` 相对路径，
然后进行[验证与放置](#verify-gvhmr-weights)。
例如：`export GVHMR_WEIGHTS=/absolute/path/to/user-acquired/ckpt`。

另一个由**用户明确选择**的来源是 [camenduru/GVHMR](https://huggingface.co/camenduru/GVHMR/tree/main)。
在 **2026-11-14 UTC**，这两个 Git LFS 对象的 SHA-256 与
[installation_assets.py](../../src/tennis_scene/installation_assets.py) 中已有的固定值一致；
大小也与经过验证的本地文件一致，并已固定在同一代码中。元数据一致不能代替对下载后字节的验证。
该镜像没有模型卡或许可证声明，也尚未确认权利人是否允许其重新分发这些 checkpoint。
上游 ViTPose 代码采用 Apache-2.0，HMR2 代码采用 MIT，但这些代码许可证不能决定权重、训练数据或 SMPL 内容的全部权利。
请查看[上游条款与署名要求](../../LICENSES.zh-CN.md#third-party-weights)，仅在自行确认获取和使用均获允许时选择该镜像。
如果无法确认，请使用已经合法获取的文件或官方来源。目前尚未确立获得授权的长期替代来源；
镜像存在并不证明官方 Drive 稳定，也不保证镜像未来持续可用。
如果选择此来源，只将这两个文件下载到暂存目录，然后执行下方验证：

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

### 验证并放置已获取的 ViTPose-H 和 HMR2 文件

将 HMR2 和表中的其他资产放在暂存目录或 `ckpt/`。[场景配置](#clone-and-sync)会校验大小和 SHA-256，并复用相同的现有文件。选择 ViTPose-H 时，将权重放到 `ckpt/vitpose/vitpose-h-multi-coco.pth`，并在[预检](#preflight)中指定 `people_models.pose=vitpose-h` 以验证权重。

<a id="preflight"></a>

## 运行前预检

```bash
source .spin/scene.env
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m src.tennis_scene.scripts.preflight event_detection.method=rule hydra.run.dir=. hydra/job_logging=disabled hydra/hydra_logging=disabled
```

预检必须返回 `status: ok` 和退出码 0。文件缺失、内容不匹配、读取失败和扩展不兼容等问题会**汇总在一起**
以 JSON 输出；只要存在任何问题，退出码就是 1。请明确修复已获取的文件，然后重新运行。
不安全的资产路径（包括指向声明根目录之外的符号链接）会与其他故障一起以 `invalid_path` 报告；
不会打开其目标或计算哈希。正常处理流程仍然拒绝这些路径，并注明在修复前无法完成运行时验证。
如果配置结构或根目录不允许安全地列出资产，JSON 会通过 `pipeline_configuration` 说明限制，
不会将未检查的资产标记为已验证。
检查范围包括 `enabled_model_assets()` 中的全部资产、DINOv3 源代码和独立权重、
可视化所需的 SMPL-H 和回归器，以及输入视频（公开示例还包括清单文件和 LICENSE）。
选择 DINO 时也会检查 DINO 源代码及其扩展。
预检不会下载文件、替换模型、执行推理或使用 GPU。源代码检查仅验证必需文件是否存在。
这项检查用于安装上表所列的公开标准流程，并非评估其他模型权重的通用命令。
请在解决所有问题后再启动处理流程。

<a id="run-the-sample"></a>

## 运行示例

```bash
source .spin/scene.env
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m src.tennis_scene.scripts.run_pipeline \
  output_directory=tennis_scene/generate/clean_install output_name=scene \
  cache.directory=tennis_scene/cache/clean_install event_detection.method=rule
```

在本仓库的共用 GPU 上，请通过[训练队列](../../.agents/skills/training-queue/SKILL.md)运行。
在 RTX 5060 Ti 上进行的全新安装验证中，从处理流程启动到场景保存耗时 **30 分 27 秒**
（[测量记录](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)）。
这是公开示例中一个片段的参考值，不包含排队等待、进程启动、资产获取、构建和可视化时间。

运行后会将 `scene.npz` 和 `scene.metadata.json` 保存到 `outputs/tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/`。
使用规则方式运行时，请检查元数据中的 `scene_schema_version=3` 和 `status=ok`。
还需通过标准读取器检查掩码、原因代码和坐标系。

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

输出缓存仅适用于此次输入、配置和代码。进行新的安装验证时，请使用新的克隆和空输出目录。
流程完整运行仅表明处理和存储约定得到满足，不保证相对于真实值的 3D 精度。
与此前使用相同输入和推理代码的运行相比，有效的球体 3D 帧数以及球员根节点/SMPL 帧数存在差异。
原因尚未确定，本次验证不保证输出逐字节相同。详情见上述测量记录。

<a id="visualize"></a>

## 可视化

请先确认 `ffmpeg -version` 执行成功，再使用同一检查点根目录中的 SMPL-H 和回归器进行渲染。

```bash
CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg .venv/bin/python -m src.tennis_scene.scripts.visualization \
  input=tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/scene.npz \
  output=tennis_scene/visualize/clean_install/scene.mp4 \
  style.player_representation=smpl
```

播放 MP4，检查球场、两位球员、网球和数据缺失的时间段。
全新安装验证中的 CPU 渲染耗时 **6 分 3 秒**（由父会话计时，包含启动时间），
生成了分辨率为 1200×800、共 1,010 帧、时长约 16.85 秒的 MP4。
父会话检查了 9 秒处的画面，确认球场、两位球员的 SMPL 网格、网球和小地图均已渲染。
与各组件输入进行对照的方法见[审查界面](../../src/tennis_scene/visualization/review/README.md)。

<a id="rehearse-clean-install"></a>

## 复现全新安装

[scripts/prepare_clean_install.py](../../scripts/prepare_clean_install.py) 在独立克隆、虚拟环境和缓存中运行同一个场景引导命令，并在 `preparation.json` 中记录步骤、引擎准备日志、经校验的复制清单、预检结果和磁盘用量。

```bash
python3 scripts/prepare_clean_install.py \
  --workspace /absolute/path/to/new-clean-install \
  --repository https://github.com/Motoki0705/tennis-lab.git --revision <commit> \
  --local-checkpoint-root /absolute/path/to/user-acquired/ckpt \
  --cuda-home /usr/local/cuda-13.0 --cuda-arch 12.0
```

测试尚未发布的分支时，请指定 `--repository /absolute/path/to/worktree` 及其提交。
脚本使用 `git clone --no-local`，因此连 Git 对象也不会与源检出目录共用。
如果工作目录已存在，脚本会拒绝使用。引擎准备和预检成功后，状态变为 `ready_for_gpu`，脚本会**在场景重建前停止**。
父会话将生成的 `run_pipeline.sh` 提交到训练队列，完成后再运行 `visualize.sh`。
请将 GPU 耗时、显存峰值、场景检查和视频审查结果补充到后续执行记录中。

[2026-10-21 的验证记录](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)表明，
CPU 准备耗时 **12 分 41 秒**，随后通过队列完成 GPU 运行、使用标准读取器检查场景，并在 CPU 上对新场景进行可视化。
本次验证的克隆来源为上述本地 worktree，而非 GitHub，使用了 `git clone --no-local` 和固定提交。
需要注册或申请的第三方资产来自用户已获取文件的校验副本。
计时不包含重新注册、手动获取文件、安装 CUDA toolkit 或配置操作系统的时间。
