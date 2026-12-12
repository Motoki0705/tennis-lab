# Ball 注釈と公開

共通の[注釈基盤](../../base/annotation/README.md)に、ball固有の予測・レビュー・教師公開を接続する。
差分編集・画像確認・教師採用は [review](review/README.md)、元動画からのプレー球注釈
`video_ball_annotation.v3` の形式・読み書き・状態別の利用判定は [video](video/README.md) を参照。

## 新規clipへの事前推論

新規planの作成時に、[標準pipelineの ball_detection](../../../tennis_scene/configs/pipeline.yaml)
からConvNeXt heatmapのcheckpointと推論設定を固定する。既定の重みは #935。
[重みの配置](../README.md#公開推論重み)を済ませたうえで、次の2つの参照を
`TaskPlan` の `model` と `inference` に渡す。

```python
from src.tasks.ball_detection.annotation.defaults import pin_scene_defaults

model, inference = pin_scene_defaults(
    layout, device="cuda", decode="opencv_jpeg_rgb24_native"
)
```

動画を保存するplanでは `decode="pyav_rgb24_native"` を指定する。媒体の契約は
[collection](../../base/annotation/collection/README.md#jpegを残して動画を削除する保存方式)を参照。
別のConvNeXtを採用するときは重み、`ConvNeXtCheckpointSpec`、`InferenceConfig` を明示して
新規planに固定する。完全なLightning checkpointを読み込む場合は信頼済みのcheckpoint rootを使う。
ハッシュで固定した重みから `load_ball_checkpoint` でモデルを厳密に復元し、種類、入力チャンネル、
窓長、入力画像サイズ、正規化の一致を検証する。

`Predictions(layout, plan).run(manifest, BallPredictionAdapter())` は、台帳に登録された
新規clipを処理する。複数clipの推論では同じadapterを渡し、モデルを共有する。
保存媒体を順次復号し、sceneと同じ `BgrToTensorTransform` でリサイズとRGBへの変換、
0〜1へのスケーリングを行う。`BallDetectionPredictor.predict` が保存済み正規化とMDD変換、
モデル実行、peak抽出と任意のsubpixel補正を担当する。注釈では指定deviceのautocastを
一時的に無効にし、呼び出し元が混合精度を使っていてもFP32でスコアを計算する。

窓長未満のclipは拒否し、最終窓は実フレームの末尾に合わせる。重複したframeには
最も中心が近い窓、同距離なら先に始まる窓の予測を割り当てる。

## 予測案の保存と再開

予測本体 `heatmap.json` と、生成時のパス・SHA-256・バイト数を記録した `heatmap.ref.json` を
一時ディレクトリに保存する。両方の書き込み後にディレクトリを
`predictions/ball/<clip-id>/<request-digest>/` へ一括で移動し、共通の `receipt.json` を保存する。
receipt保存前に中断した場合は `heatmap.ref.json` と予測本体を照合する。参照の欠損や不一致は
再推論・上書き・台帳登録をせずエラーにする。

`BallPredictions` の各行は、元動画とclipのframe番号・PTS、採用窓の開始位置と次の値を持つ。

| 項目 | 意味 |
|---|---|
| `x, y` | heatmapのpeakを元画像の画素座標へ戻した値。横は `u*(width-1)`、縦は `v*(height-1)`。閾値未満でも保存する |
| `score` | `BallPrediction.confidence`。sigmoid heatmapの最大値で、球の存在確率としては未較正 |
| `presence` | `score_threshold` 以上なら `present`、未満なら `absent`。軌道による後処理は適用しない |

前後の文脈も含めた全frameの予測を保持する。注釈対象はmanifestの `target_range` で決める。
不在予測は描画・一括確認の対象から外す。いずれの予測も初期状態は未確認で、教師への採用には
[レビューの証拠](review/README.md)が必要になる。

中断後は重み・設定・入力・予測のhash、frame・PTS・窓の対応、座標範囲とスコア判定を検証する。
保存済み予測はモデルをロードせず再利用し、receiptや台帳の未完了分を回収する。
preview・レビュー・benchmarkでも同じ予測を検証する。公開済み教師や進行中のplanを上書きしない。
