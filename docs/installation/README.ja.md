# 標準マルチカメラpipelineの導入

[English](README.md) / [日本語](README.ja.md) / [简体中文](README.zh-CN.md)

開発環境と、同期済み固定カメラ3〜5台の動画を使う公開標準シーンpipelineの導入手順です。
入力の制約と保存形式は[tennis_scene](../../src/tennis_scene/README.md)、利用条件と帰属表示は[LICENSES.ja.md](../../LICENSES.ja.md#code-license-scope)を参照してください。

<a id="requirements"></a>

## 動作環境

Linux x86-64またはWSL2で、Git、Bash、[uv](https://docs.astral.sh/uv/getting-started/installation/)と標準のLinuxツールを用意します。Ubuntuでは`git`、`coreutils`、`util-linux`を導入します。uvは`.python-version`で固定したPythonを使います。

以下の要件と測定値は`scene`向けです。`dev-gpu`は対応するNVIDIAドライバを、`dev-cpu`は上記の共通ツールを必要とします。

- NVIDIA GPU。確認済みは **RTX 5060 Ti / VRAM 16 GB**。独立clone・新venvでの公開サンプル実行中、
  `nvidia-smi`による約5秒間隔の測定最大は**GPU全体で4,928 MiB**でした。
  開始前の使用量1,215 MiB（他プロセス）を含み、冒頭約22秒とサンプル間の瞬間的なピークは測れていません。
  より小さいVRAMでの動作下限は未検証です。ホストRAM上限24 GBの既存WSL2ホストを使用し、RAMピークは未測定です。
  GPUは他の処理と共有せず実行してください。
- 対応するNVIDIAドライバと**CUDA toolkit 13系の`nvcc`**。過去のサンプル実行では
  Torch **2.14.1+cu130**、toolkit **13.0.88**、driver **610.88**を使用しました。CUDA 13.xのdriver最低系列は580、
  CUDA 13.0 GAのLinux driverは580.65.06以降です（[NVIDIAの固定版release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#cuda-driver)）。
  `nvidia-smi`の「CUDA Version」はtoolkitのインストール確認にはなりません。`nvcc --version`も確認します。
  torchとtoolkitのCUDAメジャー版が違うと拡張ビルドが停止します。現在のTorchのCUDA版は`spin doctor`で確認します。
- scene profileにはCUDA対応のホストC++コンパイラ、Ninja、ffmpegが必要です。Ubuntuでは`build-essential`・`ninja-build`・`ffmpeg`を導入します。
- ディスクは、独立clone・venv・分離したuv/HF cache・重み・サンプル・CUDA build・component cache・
  scene・全編可視化を含むworkspaceで**約20.87 GB（19.43 GiB）**を使用しました（準備完了時は約19.94 GB）。
  CUDA toolkit・OSのパッケージ・第三者資産を別途ダウンロードする作業領域は含みません。
  必要容量はcacheや実行回数で変わるため、それらと追加の出力を見込んで空きを確保してください。
  測定範囲は[導入検証記録](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)を参照してください。

資産のファイル検査・拡張のimport/dispatch検査・可視化はCPUで行います。TensorRTエンジンの作成と照合、標準pipelineの実行にはNVIDIA GPUを使います。

<a id="clone-and-sync"></a>

## cloneと用途の選択

```bash
git clone https://github.com/Motoki0705/tennis-lab.git
cd tennis-lab
```

repo rootから用途を1つ選びます。`dev-cpu`はCPU版PyTorchと開発ツールを導入します。`dev-gpu`はCUDA版PyTorchを導入し、ドライバを確認します。`scene`はTensorRTを導入し、固定版submoduleとCUDA拡張、重み、ローカルのエンジンを準備してpreflightを行います。

```bash
bash .spin/bootstrap.sh --profile dev-cpu
```

```bash
bash .spin/bootstrap.sh --profile dev-gpu
```

```bash
bash .spin/bootstrap.sh --profile scene --assets-from /absolute/path/to/user-acquired/ckpt
```

`scene`では[第三者資産の取得手順](#third-party-acquisition)に従い、`ckpt/`からの相対パスと同じ配置で`--assets-from`に指定するディレクトリへファイルを置きます。[コマンド仕様](../../.spin/README.md)に更新・診断、NHT、運用unitの案内があります。

重みの配置後、`scene` が起動時に選んだGPUで5モデルの TensorRT FP16 エンジンを作成・検査します。
`ckpt/tensorrt/` に保存されるエンジンは数GBの追加領域を使用し、利用者の環境で生成します。
再実行時は照合済みエンジンを再利用します。GPUやTensorRTの版を変えた場合の作り直しと、CPUなどでのPyTorch指定は[シーンのTensorRT設定](../../src/tennis_scene/pipeline/README.md#tensorrt-fp16)を参照してください。
共有GPUを使う場合は、エンジンの作成を含む `scene` の導入も[training queue](../../.agents/skills/training-queue/SKILL.md)から実行します。

構築後は`.venv/bin/python -m spin …`を使います。groupを指定しない`uv run`は既定のGPU groupで同期するため、CPU環境がGPU版PyTorchへ切り替わる場合があります。

<a id="dino-cuda-extension"></a>

## DINO CUDA拡張

sceneセットアップは`nvidia-smi`でドライバを、`nvcc`でtoolkitを確認し、選択したtoolkitとcompute capabilityとその根拠を表示します。toolkitが複数ある場合やGPUのcapabilityが異なる場合は、必要な値を明示します。`--cuda-home`と`--cuda-arch`は`CUDA_HOME`・`TORCH_CUDA_ARCH_LIST`より優先します。次の値はRTX 5060 Tiの例です。GPUに対応する値は[NVIDIA一覧](https://developer.nvidia.com/cuda-gpus)で確認できます。

`nvidia-smi`に表示される全GPUを対象に指定します。SASSはcompute capabilityのmajorが同じで、GPUのminorが指定値以上の場合に実行できます。汎用の`+PTX`はJITにより新しいcapabilityにも対応します。GPU用の2つのprofileでは、Torchから1台以上のGPUが見える必要があります。`CUDA_VISIBLE_DEVICES`が空なら解除するか、使うGPUのIDを指定します。

DINO・dinov3は固定commitで初期化します。既存checkoutが別commitを指している場合や変更がある場合は、作業を退避してからセットアップが表示するcheckoutコマンドに従います。

```bash
bash .spin/bootstrap.sh --profile scene --assets-from /absolute/path/to/user-acquired/ckpt \
  --cuda-home /usr/local/cuda-13.0 --cuda-arch 12.0
```

`scripts/build_dino_extension.sh`でビルドします。再実行では適合する検証済みのビルドを再利用します。ビルド入力が変わった場合は`outputs/dino_extension/`の下の新しいディレクトリへ出力します。両拡張をimportし、CPU tensorでDINOのdispatchを確認します。

新しいシェルでpreflightやpipelineを実行する前に`.spin/scene.env`を読み込みます。`PYTHONPATH`に拡張のディレクトリを、`TENNIS_LAB_DINO_EXTENSION`に使用するDINOバイナリを設定します。

<a id="required-assets"></a>

## 必要資産

配置はすべてrepo内の**実ファイル**にします。checkpoint root外へのsymlinkはpath契約で拒否されます。
preflightが既知の重みとサンプルを固定したSHA-256で検査し、再圧縮・変換・別リリースへの自動切替はしません。
ライセンスの詳しい適用範囲は[第三者重み](../../LICENSES.ja.md#third-party-weights)と
[公開物](../../LICENSES.ja.md#published-artifacts)を正とします。

<!-- checkpoint-assets:start -->
| 資産 | 配置先（`ckpt/`相対） | 入手先 | ライセンス・条件 |
| --- | --- | --- | --- |
| court | `court_detection/multiscale_depth3/b863df1f01f0.ckpt` | [配布元](https://huggingface.co/Motoki098/tennis-lab-models) | DINOv3 License |
| ball | `ball_detection/i935-mixed-ft-s42-epoch09.ckpt` | [配布元](https://huggingface.co/Motoki098/tennis-lab-models) | CC BY-NC 4.0 |
| rfdetr-l | `rfdetr/rf-detr-large-2026.pth` | [配布元](https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth) | Apache-2.0 |
| rtmpose-x | `rtmpose/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth` | [配布元](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth) | 研究用途（商用利用・再配布条件は未確認） |
| hmr2 | `hmr2/epoch=10-step=25000.ckpt` | [配布元](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) | HMR2 / MIT¹; SMPL条件は別 |
| gvhmr | `gvhmr/gvhmr_siga24_release.ckpt` | [配布元](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD) | GVHMR非商用条件 |
| body_model | `body_models/smplx/SMPLX_NEUTRAL.npz` | [配布元](https://smpl-x.is.tue.mpg.de/) | SMPL-X Model License / 登録・同意 |
| aflink | `person_tracking/AFLink_epoch20.pth` | [配布元](https://drive.google.com/file/d/1DFMUkL-dc-j8-fibcJIq-46Xoq_bFoO9/view) | AFLink重みの条件は未確認 |
| tracking_encoder | `player_association/person_vit_clip_reid.pth` | [配布元](https://drive.google.com/file/d/1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7/view) | CLIP-ReID / MIT¹ |
| smpl_faces | `body_models/smplh/neutral/model.npz` | [配布元](https://mano.is.tue.mpg.de/) | MANO / SMPL+H License / 登録・同意 |
| dinov3 | `dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | [配布元](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) | DINOv3 License / 申請 |
| smpl_hmr2_mean_params | `body_models/gvhmr/smpl_mean_params.npz` | [配布元](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/network/hmr2/configs/smpl_mean_params.npz) | GVHMR・SMPL・SMPL-X条件 |
| smpl_smplx_to_smpl | `body_models/gvhmr/smplx2smpl_sparse.pt` | [配布元](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smplx2smpl_sparse.pt) | GVHMR・SMPL・SMPL-X条件 |
| smpl_smpl_coco17_regressor | `body_models/gvhmr/smpl_coco17_J_regressor.pt` | [配布元](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smpl_coco17_J_regressor.pt) | GVHMR・SMPL・SMPL-X条件 |
| smpl_smplx_verts437 | `body_models/gvhmr/smplx_verts437.pt` | [配布元](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smplx_verts437.pt) | GVHMR・SMPL・SMPL-X条件 |
| smpl_smpl_neutral_joint_regressor | `body_models/gvhmr/smpl_neutral_J_regressor.pt` | [配布元](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt) | GVHMR・SMPL・SMPL-X条件 |
<!-- checkpoint-assets:end -->

¹ repo側のコードのライセンス表示です。コードの許諾が、学習元データ・body modelや別配布重みの
全権利を一括して許諾するとは扱いません。AFLinkは利用条件未確認のまま標準経路で継続使用する判断です。
根拠と制約は[StrongSORT NOTICE](../../src/tasks/person_tracking/strongsort_NOTICE.md)にあります。

### 自作重みと公開サンプル

sceneセットアップは[公開重み取得CLI](../../src/utils/README.md#published-detector-weights)と[公開サンプル取得CLI](../../src/utils/README.md#published-multiview-sample)でプロジェクトの公開資産を取得します。既存ファイルはその場で検証します。

サンプルは`Motoki098/tennis-lab-multiview-sample`の`video_000/clip_000`、
1920×1080・59.94006 fps・1,010フレーム・3カメラです。cam0の拡大・letterboxを含みます。
同期・出自は配布先のdataset cardを参照してください。利用条件は**CC BY-NC-ND 4.0**です。
動画とmanifest・LICENSEは以下へ配置されます。

<!-- sample-assets:start -->
| 配置先 | 入手先・条件 |
| --- | --- |
| `data/samples/cam0.mp4` | [公開Dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/cam1.mp4` | [公開Dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/cam2.mp4` | [公開Dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/clip.json` | [公開Dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
| `data/samples/LICENSE` | [公開Dataset](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample) / CC BY-NC-ND 4.0 |
<!-- sample-assets:end -->

<a id="third-party-acquisition"></a>

### 第三者の重み・body model

`.venv/bin/python`を使う取得コマンドの前に、開発profileまたはsceneセットアップでvenvを用意します。sceneセットアップは第三者資産をcatalogと照合し、`--assets-from`に指定したディレクトリからコピーします。すでに`ckpt/`に置いたファイルも同じ照合を通る必要があります。

- **RF-DETR-L・RTMPose-X**は [submodulesの取得コマンド](../../src/submodules/README.md#rf-detr-l-と-rtmpose-x-の重みの取得)で取得・照合します。
  `scene` profileは `rfdetr` extraを導入します。
- **HMR2・GVHMR**は [GVHMR公式INSTALL](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/docs/INSTALL.md)
  が案内する[公式Drive](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD)から表の2ファイルを取得します。
  GVHMR用のconda環境やYOLO・DPVOは不要です。
- **CLIP-ReID**: [公式README](https://github.com/Syliz517/CLIP-ReID/blob/eb1898b72c882875f478bebfc6d41644eece0a5d/README.md#trained-models-and-test-logs)
  の**ViT-CLIP-ReID / Market / model**を選びます。ファイル名は`Market1501_clipreid_ViT-B-16_60.pth`です。
  内容を変えず`ckpt/player_association/person_vit_clip_reid.pth`へ配置します。
  公式配布と従来使用版の同一性は[検証記録](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)にあります。
- **AFLink**: [StrongSORT公式README](https://github.com/dyhBUPT/StrongSORT#datamodel-preparation)が案内するDriveの
  `AFLink_epoch20.pth`を取得します。条件の未確認は上記NOTICEのとおりです。
- **DINOv3 ViT-B/16**: [Meta公式](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)に申請し、
  `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`を取得します。
  公開コートcheckpointはbackboneを含みますが、**現行のモデル構築にはこの単体ファイルも必要**です。
- **SMPL-X**: [公式サイト](https://smpl-x.is.tue.mpg.de/)で登録・同意し、NPZ形式のbody modelから
  `SMPLX_NEUTRAL.npz`を配置します。SMPL-Xのmale/female、SMPL本体、SMPL-HのPKLはこの標準実行には不要です。
- **SMPL-H**: [MANO / SMPL+H](https://mano.is.tue.mpg.de/)で登録・同意し、AMASS向けのExtended SMPL+Hモデルを取得します。
  展開した`neutral/model.npz`を表の場所へ置きます。可視化でmeshのfacesを読みます。PKLをNPZへ変換しません。
- **SMPL補助資産5点**: 取得・検査・配置は[src/submodulesの正本](../../src/submodules/README.md#smpl補助資産の取得)に従います。
  GVHMR公式の固定commitから取得し、`install_smpl_assets`で表の場所へ配置します。この導入ガイドでは手順を複製しません。

Google Driveのfolderは中の該当ファイルだけをダウンロードして表の名前へ配置してください。
登録・申請が必要なモデルをこのrepoから再配布したり、別のミラーで補ったりしません。

<a id="drive-quota"></a>

### GVHMRのDriveが上限超過した場合の診断と復旧

まず公式のViTPose-HとHMR2を取得します。検証が済むまで、ダウンロード先は `ckpt/` の外にします。

```bash
export GVHMR_WEIGHTS="$PWD/outputs/gvhmr-weights"
mkdir -p "$GVHMR_WEIGHTS/vitpose" "$GVHMR_WEIGHTS/hmr2"
.venv/bin/python -m gdown 1sR8xZD9wrZczdDVo6zKscNLwvarIRhP5 -O "$GVHMR_WEIGHTS/vitpose/vitpose-h-multi-coco.pth"
.venv/bin/python -m gdown 1X5hvVqvqI9tvjUCb2oAlZxtgIKD9kvsc -O "$GVHMR_WEIGHTS/hmr2/epoch=10-step=25000.ckpt"
```

**2026-11-02 UTC** の新規インストールでは、両コマンドが
`Too many users have viewed or downloaded this file recently` で失敗しました。直接ダウンロードでも、
checkpointのbytesではなく、タイトルが `Google Drive - Quota exceeded` のHTMLがHTTP 200で返りました。
これは対象ファイルの上流のダウンロード制限を示し、恒久的なリンク切れやpipelineのモデル不具合とは断定できません。
HTTP 200だけでは取得成功と判断できません。次の確認は各応答の先頭8 KiBまでを読み、ファイルを配置しません。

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

`quota_exceeded: True` が出たら診断を保存し、同じダウンロードの繰り返しを止めてください。
公式配布の一時制限が解除された後に再試行するか、上流の条件に従って取得済みの同一ファイルを使います。
取得済みファイルのrootを `GVHMR_WEIGHTS` に設定し、上記コマンドの `vitpose/` と `hmr2/` の相対パスを保って
[検証と配置](#verify-gvhmr-weights)へ進んでください。
例: `export GVHMR_WEIGHTS=/absolute/path/to/user-acquired/ckpt`。

利用者が**明示的に選択する**取得先として、[camenduru/GVHMR](https://huggingface.co/camenduru/GVHMR/tree/main)があります。
**2026-11-14 UTC** に、対象2ファイルのGit LFSオブジェクトのSHA-256が
[installation_assets.py](../../src/tennis_scene/installation_assets.py)の既存の固定値と一致することを確認しました。
サイズも検証済みのローカルファイルと一致し、同じコードに固定しています。メタデータの一致は取得後のbytes検証を代替しません。
このミラーにはモデルカードやライセンス表示がなく、権利者が当該checkpointの再配布を許可しているかは確認できていません。
上流のViTPoseコードはApache-2.0、HMR2コードはMITですが、それだけで重み・学習データ・SMPLに関する全権利は判断できません。
[上流の利用条件と帰属表示](../../LICENSES.ja.md#third-party-weights)を確認し、取得・利用が認められると利用者自身で判断した場合だけ選んでください。
判断できなければ、適法に取得済みのファイルか公式配布を使ってください。許可を確認できた長期的な代替配布元は確立していません。
ミラーの存在は、公式Driveの安定性やミラーの将来の継続性を示しません。
この取得先を選ぶ場合は、対象2ファイルだけを一時保存先へ取得し、必ず次の検証へ進みます。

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

### 取得済みViTPose-HとHMR2の検証と配置

HMR2と表のほかの資産を作業ディレクトリか`ckpt/`に揃えます。[sceneセットアップ](#clone-and-sync)がサイズとSHA-256を照合し、同一の既存ファイルを再利用します。ViTPose-Hを使う場合は `ckpt/vitpose/vitpose-h-multi-coco.pth` へ置き、`people_models.pose=vitpose-h` を指定した [preflight](#preflight) で重みを検証します。

<a id="preflight"></a>

## 一括確認

```bash
source .spin/scene.env
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m src.tennis_scene.scripts.preflight event_detection.method=rule hydra.run.dir=. hydra/job_logging=disabled hydra/hydra_logging=disabled
```

`status: ok`と終了値0が必要です。欠損・内容の不一致・読取失敗・拡張の不適合を**全件まとめて**
JSONへ出力し、1件でもあれば終了値1になります。入手したファイルを明示的に直し、再実行してください。
宣言したroot外へのsymlinkを含む不正な資産パスは、他の不具合とともに`invalid_path`で報告し、
参照先を開いたりhashを計算したりしません。通常のpipelineも引き続き拒否します。
修復までは完全なruntime検証ができないことを示します。設定構造やrootが不正で安全に一覧を作れない場合は、
資産を検査済みとはせず、JSONの`pipeline_configuration`にその制約を報告します。
`enabled_model_assets()`の全資産に加え、DINOv3 sourceと単体重み、可視化のSMPL-H・regressor、
入力動画（公開サンプルならmanifest・LICENSEも）を検査します。ダウンロード・モデルの代替・推論・GPU使用は行いません。
DINO を選ぶ場合は、その source と CUDA 拡張も検査します。
ソースは必要ファイルの存在を検査します。
別モデルの重みを評価する汎用コマンドではなく、上表の公開標準経路を導入するための検査です。
すべての不具合を解消してからpipelineを開始してください。

<a id="run-the-sample"></a>

## サンプルで3D再構成

```bash
source .spin/scene.env
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m src.tennis_scene.scripts.run_pipeline \
  output_directory=tennis_scene/generate/clean_install output_name=scene \
  cache.directory=tennis_scene/cache/clean_install event_detection.method=rule
```

このrepoの共有GPU上では[training queue](../../.agents/skills/training-queue/SKILL.md)から実行します。
RTX 5060 Tiでのクリーン導入検証では、pipeline開始からscene保存まで**30分27秒**でした
（[実測記録](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)）。
公開サンプル1clipの参考値で、queue待ち・プロセス起動・資産取得・ビルド・可視化は含みません。

`outputs/tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/` に `scene.npz` と `scene.metadata.json` が保存されます。
rule方式の実行結果ではmetadataの`scene_schema_version=3`・`status=ok`であることを確認します。
正規readerでのmask・理由コード・座標系の検査も必要です。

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

出力cacheはこの入力・設定・コードに対するものです。新しい導入検証では新規cloneと空の出力先を使います。
完走は処理・保存契約の成立を示し、真値に対する3D精度の保証にはしません。
同じ入力・推論コードの先行実行とは、有効なball 3Dや選手root/SMPLのフレーム数に差がありました。
原因は未確定であり、同一byteの出力を保証する検証ではありません。詳細は上記の実測記録を参照してください。

<a id="visualize"></a>

## 可視化

`ffmpeg -version`が成功することを確かめ、同じcheckpoint rootのSMPL-H・regressorを使って描画します。

```bash
CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg .venv/bin/python -m src.tennis_scene.scripts.visualization \
  input=tennis_scene/generate/clean_install/people-models/rfdetr-l+rtmpose-x/scene.npz \
  output=tennis_scene/visualize/clean_install/scene.mp4 \
  style.player_representation=smpl
```

MP4を再生して、コート・両選手・ボールと欠測区間を確認します。
クリーン導入検証のCPU描画は**6分3秒**（親セッションの計時、起動時間込み）で、
1200×800・1,010フレーム・約16.85秒のMP4を生成しました。親セッションが9秒時点のフレームで
コート・両選手のSMPL・ボール・ミニマップの描画を確認しています。
componentごとの入力との照合は[review UI](../../src/tennis_scene/visualization/review/README.md)を参照してください。

<a id="rehearse-clean-install"></a>

## クリーン導入の再検証

[scripts/prepare_clean_install.py](../../scripts/prepare_clean_install.py)は、独立したclone・venv・cacheで同じscene bootstrapを実行します。手順、エンジン準備のログ、検証済みのコピー記録、preflight結果、使用容量を`preparation.json`へ記録します。

```bash
python3 scripts/prepare_clean_install.py \
  --workspace /absolute/path/to/new-clean-install \
  --repository https://github.com/Motoki0705/tennis-lab.git --revision <commit> \
  --local-checkpoint-root /absolute/path/to/user-acquired/ckpt \
  --cuda-home /usr/local/cuda-13.0 --cuda-arch 12.0
```

未公開branchを試す場合は`--repository /absolute/path/to/worktree`とそのcommitを指定できます。
`git clone --no-local`を使い、git objectも元checkoutと共有しません。既存workspaceは拒否します。
エンジンの作成・検査とpreflightが成功すると`ready_for_gpu`になり、**シーン再構成の前で停止**します。
生成された`run_pipeline.sh`を親がtraining queueへ投入し、完了後に`visualize.sh`を実行します。
GPUの所要時間・ピークVRAM・scene検査・動画確認は、その後の実行記録へ追記してください。

2026-10-21の[検証記録](../../knowledge/nodes/tennis_scene/000030-run-clean-standard-install-20261021.md)では、
CPU準備**12分41秒**の後、queue経由のGPU完走・正規readerによるscene検査・新sceneのCPU可視化を確認しました。
この検証のclone元はGitHubではなく上記worktreeで、`git clone --no-local`と固定commitを使用しました。
登録・申請が必要な第三者資産は利用者取得済みファイルの検査・コピーであり、新規登録・手動取得や
CUDA toolkit・OSの導入時間は含みません。
