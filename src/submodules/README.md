# `src/submodules` — typed model submodules

`third_party/GVHMR` が提供していた前処理モデル群（person tracking / 2D pose /
画像特徴）と GVHMR 本体を、メインの `.venv` で完結して動くように移植した
パッケージです。`src/tennis_scene` の GVHMR コンポーネントはここに依存し、
`third_party/GVHMR` のコードには依存しません。学習済み重みとbody modelは
`ckpt/` に実体を配置し、checkpoint rootから参照します。

DINO person検出は `third_party/DINO` の公式git submoduleを型付きwrapperから
利用します。上流コードは `src/submodules` へコピーしません。

## 構成

```
src/submodules/
├── models/            # 型付きの推論モデル（下流はここだけ見ればよい）
│   ├── _base/         # BaseInferenceModel: load/unload/predict の共通契約
│   ├── dino/          # DinoPersonDetector: frame(s) -> person boxes
│   ├── rfdetr/        # RFDetrPersonDetector: frame(s) -> person boxes
│   ├── tracker/       # 共通のtrack契約・bbox補間・足元polygonフィルタ
│   ├── vitpose/       # ViTPosePose2D: video + boxes -> COCO-17 keypoints
│   ├── rtmpose/       # RTMPoseXPose2D: video / frames + boxes -> COCO-17 keypoints
│   ├── hmr2/          # Hmr2FeatureExtractor: video + boxes -> (F, 1024) features
│   └── gvhmr/         # GvhmrMeshRecovery: keypoints+boxes+features -> SMPL-X params
│                      # SmplVertexReconstructor: params -> SMPL vertices (F, 6890, 3)
└── vendor/            # GVHMR研究コードと、RTMPose-XのCSPNeXt/RTMCC推論
```

## 共通インターフェース（`models`）

下流のcanonical importは`src.submodules.models`だけです。`models/_base`や各
model family packageは内部実装であり、同じsymbolを再exportしません。すべての
モデルは `BaseInferenceModel[RequestT, ResultT]` を実装します。

- 構築は軽量（重みは触らない）。`load()` は冪等、`unload()` で解放。
- `predict(request) -> result` は自動 load + `torch.no_grad` 込み。
- deviceは`"auto"`のみavailabilityに応じて選択し、明示したCUDAが利用できない場合はmodel構築前にエラーにする。CPUへの暗黙fallbackは持たない。
- `GvhmrRequest`は`(F,17,3)` keypoints、`(F,3)` boxes、`(F,1024)` features、frame/device/dtypeと正の画像・bbox寸法を構築時とvendor entry直前に検証する。
- request / result はモデルごとの frozen dataclass。
- `TrackRequest.num_tracks=None, interactive=False`は全trackを返し、検出0件も空結果にする。`observed_mask`はbbox補間と実検出を区別する。
- `filter_detections_by_footpoint`は評価で共有する足元polygonフィルタです。標準sceneのDINO検出・StrongSORT++追跡とIO契約は[scene pipeline README](../tennis_scene/pipeline/README.md)を参照してください。
- `Pose2DRequest` / `ImageFeatureRequest`の`frame_indices`を指定すると、明示したsource frameを逐次decodeし、全動画をRAMへ展開せずcrop batchを作る。
- `Pose2DFrameSequenceRequest`は明示したBGR画像列とframe ID・boxを受け、動画と同じcrop/正規化/復号でViTPoseを実行する。JPEG storeやRGB増強を動画へ再圧縮せず接続できる。同一frameの複数人物を受理し、要求frameの欠落・順序不整合・画像サイズ変更は停止する。最後の要求frameまでだけを読み、全clipの入力hash/PTS検証は呼び出し側が担当する。
- 複数sourceからcropをまとめる呼び出し側は`iter_frame_person_crops`で同じ画像前処理を使い、ViTPoseとHMR2の`predict_crops`に渡す。cropの上限と結果のsource対応は呼び出し側が管理する。
- `ViTPosePose2D`のcrop batch progressは既定で表示する。呼び出し側が別途進捗を報告する場合は`show_progress=False`で抑制できる。

DINOの実行前に[導入案内](../../docs/installation/README.ja.md#dino-cuda-extension)に従いbinaryを選択します。

```python
import cv2

from src.submodules.models import DinoPersonDetector, PersonDetectionRequest

detector = DinoPersonDetector(
    checkpoint="/absolute/path/to/dino.pth",
    repository="/absolute/path/to/third_party/DINO",
    device="cuda",
    confidence=0.30,
    short_side=800,
    max_long_side=1333,
)
frame = cv2.imread("frame.jpg")
assert frame is not None
try:
    detections = detector.predict(PersonDetectionRequest(frame))
finally:
    detector.unload()
```

複数画像には `detector.predict_batch(requests, *, batch_size=1)` を使います。
`requests` は `PersonDetectionRequest` の列、戻り値は同じ順序・同じ件数の
`list[PersonDetectionResult]` です。前処理後の `(3, H, W)` が一致する連続した入力だけを、
最大 `batch_size` 件ずつstackします。形状が変わる箇所と上限で分割し、最後の端数も実行します。
形状を揃えるpaddingやresize設定の変更、入力の並べ替えは行いません。
元画像サイズが異なっていても前処理後の形状が同じなら同じbatchに入り、boxは各画像の元の
ピクセル座標へ戻ります。confidenceの `>=` 判定とscore降順のrowは単一画像と同じです。
`merge_duplicate_person_boxes` は引き続きpipeline側で画像ごとに適用します。
`dino_batch_item_requirements`は、画像サイズとresize設定から互換shapeと明示的な入出力配列の見積りを返します。

```python
requests = [PersonDetectionRequest(frame) for frame in frames_bgr]
results = detector.predict_batch(requests, batch_size=2)
single_image_batches = detector.predict_batch(requests, batch_size=1)
```

`batch_size` は正の整数で、既定値の1は1画像ずつのforwardを明示します。
`predict(request)` も同じ前処理・復号を使います。空の入力列はモデルをloadせず空のlistを返し、
無効なbatch上限・画像はエラーになります。前処理済み画像は最大1batch分（形状比較用の次の1画像を除く）
だけ保持します。実GPUで確認したbatch値・数値差・速度・VRAMは
[受入記録](../../knowledge/nodes/tennis_scene/000042-run-dino-batch-api-20261116.md)を参照してください。

標準シーンの RF-DETR-L・RTMPose-X・CLIP-ReID・HMR2・GVHMR は TensorRT FP16 を使います。
エンジンの作成と配置、PyTorch の明示選択、DINO・ViTPose-H の個別設定は[シーンのTensorRT設定](../tennis_scene/pipeline/README.md#tensorrt-fp16)を参照してください。

`RFDetrPersonDetector` は同じ request と result を使います。PyTorch と ONNX export に
`uv sync --locked --extra rfdetr` が必要です。TRT16 は明示したバッチのエンジンを使います。
`RTMPoseXPose2D` は `Pose2DRequest`、`Pose2DFrameSequenceRequest` の square box に対応します。
元画像の矩形 box を保つ場合は `RTMPoseBoxSequenceRequest` に xyxy を渡します。
`iter_rtmpose_crops` が返す uint8 BGR の `(N,384,288,3)` と元座標の `(cx,cy,w,h)` は
`submit_crops` に渡せます。両モデルのシーンでの選択とスコアの意味は
[人物モデルの選択](../tennis_scene/pipeline/README.md#人物モデルの選択)を参照してください。

## デモ

保存済みの入力pose・観測mask・3D身体と配置拒否を同じsource frameで確認する
読取専用UIは[保存GVHMR / Pose review](visualization/review/README.md)を参照してください。

## 必要な資産

| 資産 | 場所 | 備考 |
|---|---|---|
| RF-DETR-L / RTMPose-X 重み | `ckpt/{rfdetr,rtmpose}/` | 標準の人物検出・2D姿勢。取得手順は下記参照 |
| HMR2 / GVHMR 重み | `ckpt/{hmr2,gvhmr}/` | モデル重みの実体。外部sourceの場所と分離 |
| DINO 4-scale Swin-L / ViTPose-H 重み | `ckpt/dino/checkpoint0029_4scale_swin.pth` / `ckpt/vitpose/vitpose-h-multi-coco.pth` | 従来モデルを選ぶ場合に使用 |
| DINO source | `third_party/DINO/` | DINOを選ぶ場合に使用。git submoduleで版を固定 |
| SMPL-X 本体 (`SMPLX_NEUTRAL.npz`) | `ckpt/body_models/smplx/` | 要ライセンス登録: https://smpl-x.is.tue.mpg.de/ |
| SMPL補助資産5点（regressor・変換・頂点index・平均パラメータ） | `ckpt/body_models/gvhmr/` | 利用者がGVHMR公式から取得。下記参照 |
| SMPL-H（facesをレンダリングに使用） | `ckpt/body_models/smplh/{neutral,male,female}/model.npz` | SMPL と SMPL-H は同一トポロジー |
| SMPL-H（ACCAD adapter用） | `ckpt/body_models/smplh/SMPLH_{MALE,FEMALE}.pkl` | 既存PKLを変換せず配置 |

scene pipelineは重みの配置に `paths.checkpoint_root` を使います。
`paths.external_asset_root` はDINO等の外部source専用です。旧配置から移す際は原本を保持し、
コピー元/先のSHA-256一致を確認してからckptへ配置します。旧パスを探索するfallbackはありません。
SMPL-X/SMPL-H本体、SMPL補助資産、外部重みはgitへ追加しません。

### RF-DETR-L と RTMPose-X の重みの取得

[LICENSES.ja.md](../../LICENSES.ja.md#separately-obtained-weights) に公式配布元と条件があります。
RTMPose-X の重みは研究用途で使います。RF-DETR-L の PyTorch 実行には `uv sync --locked --extra rfdetr` で依存を導入します。
次のコマンドは指定した重みを取得し、SHA-256 を照合してから `paths.checkpoint_root` 配下に配置します。

```bash
.venv/bin/python -m src.submodules.scripts.install_people_model_checkpoint \
  --checkpoint-root "$PWD/ckpt" --model rfdetr-l
.venv/bin/python -m src.submodules.scripts.install_people_model_checkpoint \
  --checkpoint-root "$PWD/ckpt" --model rtmpose-x
```

`--list` で公式 URL・配置先・期待する SHA-256 を表示します。
`--verify-only` は既存ファイルを照合します。既存ファイルの SHA-256 が異なる場合は停止します。

### SMPL補助資産の取得

5点は **[GVHMR公式リポジトリ](https://github.com/zju3dv/GVHMR/tree/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1)**
の固定commit `ee960bb6e2ea2d381aa97f08e9b71ef320b624b1` から利用者が取得します。
各ファイルの公式配布パス・用途・条件は [LICENSES.ja.md](../../LICENSES.ja.md#smpl-auxiliary-assets)
を参照してください。本repoにはバイナリを同梱せず、自動ダウンロードもしません。

先に [GVHMRの条件](vendor/gvhmr/LICENSE) と
[SMPL](https://smpl.is.tue.mpg.de/modellicense.html)・
[SMPL-X](https://smpl-x.is.tue.mpg.de/modellicense.html) の条件を確認してください。
[GVHMR公式導入手順](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/docs/INSTALL.md)
が案内するとおり、body model本体はSMPL/SMPL-Xの公式サイトで登録・同意して取得します。
以下は、その条件に従って利用する補助資産の配置手順です。GVHMR用の別環境の構築は不要です。

```bash
git clone --filter=blob:none --no-checkout https://github.com/zju3dv/GVHMR downloads/gvhmr-assets
git -C downloads/gvhmr-assets checkout ee960bb6e2ea2d381aa97f08e9b71ef320b624b1 -- \
  LICENSE hmr4d/utils/body_model hmr4d/network/hmr2/configs/smpl_mean_params.npz
.venv/bin/python -m src.submodules.scripts.install_smpl_assets \
  --gvhmr-root "$PWD/downloads/gvhmr-assets" --checkpoint-root "$PWD/ckpt"
```

両rootは絶対パスで明示し、`--checkpoint-root` には実行設定の `paths.checkpoint_root` を指定します。
5点すべてのSHA-256を検査してから、次の場所へコピーします。
欠損・異なる版・配置先の競合はエラーにし、別の資産へ切り替えません。

```text
ckpt/body_models/gvhmr/
├── smpl_coco17_J_regressor.pt
├── smpl_neutral_J_regressor.pt
├── smplx2smpl_sparse.pt
├── smplx_verts437.pt
└── smpl_mean_params.npz
```

取得元URL・配置先・期待するSHA-256は以下で確認できます。

```bash
.venv/bin/python -m src.submodules.scripts.install_smpl_assets --list --checkpoint-root "$PWD/ckpt"
```

2026-10-19に、公式配布の5点が旧同梱版とすべてbyte単位で一致することを確認しました。
生成による置き換えは行っていません。設定の `people_models.smpl_assets` はCHECKPOINT root相対です。
旧 `bundled_assets` は受け付けません。可視化・Blenderも同じCHECKPOINT rootを参照します。
PLCSの生成・chunked学習では、SMPL-Hと同じ `paths.external_asset_root`（既定 `ckpt`）
から `body_models/gvhmr/smpl_coco17_J_regressor.pt` を解決します。

The five SMPL auxiliary files are user-acquired from the pinned official GVHMR
checkout. Review the upstream terms and register for SMPL/SMPL-X body models
before use. The command above verifies all five hashes and installs them into
your checkpoint root; it neither downloads nor regenerates model data.

## 上流コードの扱い

GVHMRはメイン環境との競合を避けるため `vendor/gvhmr/` に移植しています。一方、
DINOは上流ソースを変更せず `third_party/DINO/` のgit submoduleから読み込み、型付きの
推論契約だけを `models/dino/` に置きます。

DINO利用時のsubmodule初期化・CUDA toolkit要件・拡張ビルドは
[導入手順](../../docs/installation/README.ja.md#dino-cuda-extension)を正本とします。
PyTorch互換修正は出力ディレクトリ内の生成ソースだけに適用し、submodule自体は変更しません。

`validate_dino_extension()`は明示したbinaryにCPUテンソルを渡し、
forward/backwardが上流のCPU非対応エラーへ到達することを確認します。import可能でも
古いPyTorch APIで停止するバイナリは拒否します。CUDA kernelの動作・精度は別途queueで検証します。
指定したbinaryを実行時にも使い、共有の古いビルドへの自動切替はしません。
