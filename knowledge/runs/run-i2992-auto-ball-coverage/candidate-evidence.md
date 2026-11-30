# 全長チャンクの検出証拠

## 既存の保存形式

C6 の `unsegmented ball` は `ball_detection` と `ball_points` をチャンク・カメラ別に保存し、
完了 JSON が各 artifact を指す。固定モデルの `ball_detections` v2 には、
閾値と線形ゲートを適用したトップレベルの `uv_px`・`confidence`・`observed` と、
次の閾値前の `evidence` がある。

| 配列 | 軸と意味 |
|---|---|
| `candidate_uv_px` | `float32[T,K,2]`、元映像の画素座標 |
| `candidate_scores` | `float32[T,K]`、モデルのスコア |
| `candidate_valid` | `bool[T,K]`、NMS スロットが存在するか |
| `heatmaps` | モデル出力格子の全フレーム。現行トップ1と subpixel 座標の復元に使う |
| `selected_window_start`・`selected_time_index` | 各フレームの検出に採用したモデル窓と窓内時刻 |

`T` はチャンクの全フレーム、既定の `K` は8。
候補配列は選ばれたモデル窓に対応し、スコア0.50未満の有効スロットを含む。
C6 で保存した形式を全長チャンクに使い、同じ候補を複製するファイルは作らない。
[検出 artifact](../../../src/tennis_scene/pipeline/components/ball/ball_detection.py) ·
[証拠の契約](../../../src/tennis_scene/pipeline/components/ball/ball_evidence.py)

C6 の先頭チャンク cam0 の完了 descriptor と候補3配列の checksum を照合した。
train の `clip_000` に重なる356フレームでは、有効な2,848スロットのうち2,756スロットが0.50未満だった。
[保存済み artifact の監査結果](candidate-evidence-audit.json)

## CPU で閾値から再生する経路

1. C6 修正後の同じ整数軸で全長を一度書き出す。GPU half では標準 i935 と
   `ball_detection.candidates.max_candidates=8` を明示し、`ball_detections` v2 の完了 JSON を固定する。
   出力は版付きとし、入力映像・同期・各チャンクのメディア SHA-256、校正と向き、重み、
   detector 設定、実行 HEAD をその版で記録する。
2. 原本の完了 JSON と依存 descriptor を照合する。出所が実行済みモデルであること、
   全チャンク・カメラの時刻軸、検出設定、K=8 の証拠、checksum を確認する。
   既存の `BallCandidateDecoder` で heatmap の argmax と subpixel 座標を復元する。
   現行の argmax と NMS の先頭が同じセルとは限らないため、現行設定の再生は argmax を使う。
3. そのチャンク・カメラで指定スコアと既存の `apply_trajectory_gate` を適用し、
   `BallPointsModule(method=current)` に同じ閾値・subpixel 設定を渡す。
   元の検出証拠と新しい受理マスクを分け、consensus と LOESS は標準の処理を使う。
   まず score 0.50 と既存ゲートの再生を保存済み出力に照合する。
   C6 の `--detector-receipt` は検出 artifact を load してその後の点選択を再生する入口で、
   受理マスクは作り直さない。閾値とゲートを変更する経路では、保存済み検出証拠から受理を明示的に再実行する。
4. 登録済み三角測量・補完の設定を使い、候補ごとに `times`、`positions`、`valid`、`observed`、
   `fps`、`chunk_starts` を記録する。`observed` は検出器支持、
   `valid` は診断再生に使える座標のマスクで、補完を使う条件では `valid & ~observed` が補完を示す。
   同じ版に設定と入力ハッシュを記録し、候補間の時刻軸を一致させる。
   参照や注釈を含む操作は、候補軌道を固定した後の採点で行う。

CPU 再生では GPU detection の compute/load 設定を変えず、版ごとの候補軌道とレシートを別に書く。
原本の参照と入力を保つことで、採用時は同じ全長チャンク検出を窓作成と全長実行に使える。
[既存のCPU再生](https://github.com/Motoki0705/tennis-lab/blob/ca56f6ccb0d036bd8bed5d3d6e31464dfc5b67ce/src/tennis_scene/unsegmented/README.md)
