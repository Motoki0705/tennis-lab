# 1コマ1点のボール位置比較

作りの違う検出器を、同じコマ・同じ採点で比べる（#4894）。どの方式も30 Hzの各コマで、しきい値をかけずに一番有力な1点を答える。

| ファイル | 役割 |
|---|---|
| `cases.py` | 入力のSHA-256固定、30 Hzのコマ、`observed`の正解、手前／奥・手首との距離、目視確認済みの点 |
| `predictions.py` | 予測の保存形式。採点はこの形式だけを読む |
| `scoring.py` | 指標、clip単位の区間、2つの予測の比較 |
| `saved_candidates.py` / `scene_detector.py` / `position_prior.py` | i935の保存済み候補 / 標準sceneのX3D/CSN＋DPT / 位置の傾向だけの参照 |

## 決まりごと

- **コマ**：#4891の入力表の`frame`を使う。元動画は59.94 fpsなので、1コマおきとは一致しない（約8秒後に奇数コマへずれる）。
- **正解**：`kind == observed`の`xy_native`（1920×1080 px）だけ。testの注釈は開かない。
- **候補なし**：外れとして数え、`no_candidate`にも件数を出す。
- **集計**：視点 → clip → 全clipの順に平均する。95%区間はclipの再抽出（10,000回、seed 42）。全点をまとめた値は`pooled`。
- **`pair/first`・`pair/second`**：30 Hzの順番で2コマずつ組にした1・2枚目。元動画のコマ番号の偶奇ではない。
- **`court_half`・`wrist`**：#4891の公開3Dから決める。ラリー区間外は`court_half/unknown`。`near_wrist`は手首から100 px以内。
- **目視確認済みの点**：外部注釈やi935の候補を見て付けた印を含み、両者から独立していない。

## 予測形式 `ball_top_point_predictions.v1`

1視点1ファイル`<clip>-<camera>.npz`と`manifest.json`。

| 配列 | 型 | 内容 |
|---|---|---|
| `frame` | int64 `[T]` | 元動画のコマ番号（入力表と同じ） |
| `xy` | float32 `[T,2]` | 1920×1080 px。画素中心が整数。候補なしはNaN |
| `score` | float32 `[T]` | 0〜1。候補なしは0 |
| `valid` | bool `[T]` | 候補の有無 |

新しい方式は`write_predictions`で書く。checkpointのSHA、データdigest、commit、未commitの変更の有無がmanifestに残る。

## 実行

```bash
E="python -m src.tasks.ball_detection.scripts.evaluate --mode top_point"
IN="--dataset <ball_detection/meiji> --timeline <match001-v1/inputs>"
$E saved-candidates $IN --evidence <i2741-v1> --output <dir>
$E position-prior $IN --output <dir>
$E scene-detector $IN --videos <matches/match_001/clips> --checkpoint <pt> --checkpoint-sha256 <sha> --model <name> --output <dir>
$E score $IN --teacher <match001-v1/teacher> --audit <audit-reference> --predictions <dir> --output <report.json>
$E compare $IN --baseline <dir> --candidate <dir> --reference <位置の傾向のdir> --output <comparison.json>
```

パスはすべて絶対パス。既存の出力は上書きしない。`scene-detector`はCUDAを使うのでtraining queueから実行する。
