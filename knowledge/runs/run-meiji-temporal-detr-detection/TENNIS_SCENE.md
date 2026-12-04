# Tennis Scene への接続

標準経路の人物検出と追跡は camera ごとに独立する。比較 run の stride 1 sidecar は全元フレームと camera 内の ID を保持する。これを使う実験経路は下記の2通り。標準 recipe では検出、ViTPose、CLIP、StrongSORT++／AFLink／GSI、コート上の選手選別、視点間対応の順に進む。 [標準経路](../../../src/tennis_scene/pipeline/README.md#処理単位) · [person_tracking](../../../src/tasks/person_tracking/README.md)

## 検出段だけを置き換える

時系列 decoder の人物行を、元ピクセルの `xyxy` と `float32` score の `person_detections` v2 に変換する。camera と clip を固定し、空フレームも含めて全 T フレームの `frame_offsets`（`int64[T+1]`）と昇順で一意の `source_rows` を作る。保存済みの標準 stride 1 sidecar から公式閾値 score ≥0.80 の行を選び、sidecar のフレーム内 query 行と変換後の行の対応を保存する。 [検出 v2 実装](../../../src/tennis_scene/pipeline/components/people/person_detection.py) · [接続の実行入口](scene_connection.py)

ViTPose と CLIP を新しい検出行から生成し、既存 tracker を使う。pose と外観は検出と同じ camera・frame offset・元行 ID が必要。画像外まで伸びる box の crop は既存の各 extractor の座標処理と無効 crop の扱いに従う。ViTPose の COCO17 は `(N,17,3)`（元ピクセルの座標と joint confidence）、外観は既定 CLIP の `(N,1280)`、有効行は L2 正規化し、無効行は zero と mask で保持する。従来の検出結果を元にした特徴は、新しい行や crop と一致する場合に限って再利用できる。この経路で標準追跡を固定した検出器置換の効果を測る。 [特徴の対応検査](../../../src/tennis_scene/pipeline/components/people/person_features.py) · [CPU 追跡](../../../src/tennis_scene/pipeline/components/people/person_tracking.py)

## 検出と追跡を置き換える

native ID を camera-local の `int64` ID として `person_tracks` v7 に写し、`boxes_xyxy[P,T,4]` と `observed[P,T]` を作る。各 track の初期 `source_track_ids` はその ID だけを持つ。`origin=0` の native 観測BBoxから pose と外観を計算し、経路内で一意の行番号を `TrackEvidence.detection_rows` に格納する。sidecar の `raw_index` と native ID の対応も保存する。保持・予測・由来不明を含む未観測位置は evidence 行番号 `-1`、pose と埋め込みはゼロ、mask は false。 [追跡 v7 契約](../../../src/tennis_scene/pipeline/components/people/person_tracking.py) · [TrackEvidence の契約](../../../src/tasks/person_tracking/sequence.py)

この経路では native tracker がカメラ内の ID を作り、StrongSORT++／AFLink／GSI の代わりに v7 成果物を供給する。標準 pose 出力は選別後の v7 が持つ ViTPose evidence を参照するため、ID と BBox だけの成果物では下流の観測が揃わない。コート上の選手選別と calibrated `player_association` は独立した段として使う。視点をまたぐ同一性は `player_association` がカメラ幾何・side・外観から求める。 [選手選別](../../../src/tennis_scene/pipeline/components/people/player_selection.py) · [観測 pose](../../../src/tennis_scene/pipeline/components/people/pose_estimation.py) · [視点間対応](../../../src/tennis_scene/pipeline/components/people/identity.py)

## 代表1視点の接続結果

保存済み TAQ PT16 標準 stride 1 の `028/cam3` 全1,288フレームと `004/cam3` 全586フレームを両経路で処理した。#2363 の媒体・校正・選別設定を照合し、`person_detections` v2、特徴、`person_tracks` v7 を ClipStore の codec で保存・再読込した。両経路とも標準の `player_selection` v3 と `pose_estimation` v2 の契約を満たし、選別後の COCO17 観測maskが選別済み追跡と一致した。TAQ の検出と native track は保存行を再利用した。MeMOTR の全query R50 は43.47%で、この接続比較の対象は TAQ とした。 [接続 receipt とハッシュ](followup/scene-connection.json) · [全query の確認](RECALL_AUDIT.md)

| clip・camera | 経路 | 追跡 ID 数 | 選別グループ数（元の track ID） | 選別グループの観測点数 |
| --- | --- | ---: | --- | ---: |
| 028/cam3 | #2363 標準 | 26 | 4（1、2、6、43） | 4,387 |
| 028/cam3 | TAQ decoder ＋ 標準追跡 | 9 | 2（1、3） | 2,563 |
| 028/cam3 | TAQ native ID | 6 | 2（1、3） | 2,576 |
| 004/cam3 | #2363 標準 | 15 | 5（1、3、4、10） | 2,156 |
| 004/cam3 | TAQ decoder ＋ 標準追跡 | 6 | 1（1） | 573 |
| 004/cam3 | TAQ native ID | 4 | 1（1） | 586 |

グループは cam3 内で選別された観測の単位。交差の2人がともに採点対象となる13点で、両者を別々の観測BBoxに IoU ≥0.50 で割り当てた点数を数えた。下記の ID は各経路内の値。 [フレーム別の対応・選別・局所ID](followup/scene-connection.json)

- **028/cam3 f641**　交差の選手1・2に独立boxが対応したのは標準3/13点、TAQの両経路で8/13点。標準は f633 でID 2・6がそれぞれ対応し、f641では選手1にID 2だけが対応した。f649では2人とも対応が途切れた。TAQの両経路は f633・641・651で選手1・2をID 1・3として選別後にも保持した。f649では decoder 経路で両者が採点上欠測し、native 経路は選手2だけを保持した。f641の手前2人は標準で対応があり、TAQの両経路で欠測した。
- **004/cam3 f282**　標準は交差の選手0・1を f270 でID 10・1、f290でID 1・10の個別boxへ対応させた。中心 f282では2人を囲むID 1のboxが見えるが、両者への独立対応は得られなかった。2人同時の独立対応は標準2/13点、TAQの両経路0/13点。TAQ は全13採点点で交差の2人が欠測し、選別で残ったID 1は遠方の選手4に対応した。

各25連続フレームの4面 overlay を1920×1080・H.264・約14.99 fpsで保存し、中心と前後のフレームを目視した。queue ログの receipt ハッシュ、各媒体・出力、両経路の保存配列を照合した。4視点への拡張では、選手選別・視点間対応の停止理由と三角測量の観測数・再投影誤差が追加の検証項目になる。 [2区間の保存先・SHA-256・目視点](followup/scene-connection.json) · [#2636 の事象](../run-meiji-stopped-clip-observations/events.json)

### 代表1視点の接続手順

`archive` に #2363 の `i2363-all-v1`、`sequence` に TAQ PT16 標準条件の `sequence` を指定する。`vitpose_engine` と `clip_engine` はそれぞれ #2363 の ViTPose-H と CLIP-ReID の engine ディレクトリ。ViTPose-H は8 crop/バッチで flip 有効、CLIP-ReID は16 crop/バッチ。両モデルと AFLink の資産ハッシュを #2363 の記録と照合する。clipごとに新しい `out` を用意し、共有 training queue の `half` で次のコマンドを実行する。 `--inputs-only` は媒体・成果物の照合と行数の集計をCPUで行う。 [#2363 の資産と測定](../run-i2363-trt-player-video/README.md) · [TAQ 保存済み条件](pt16/pt16-evidence.json)

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B "$run/scene_connection.py" \
  --cohort "$bench/multiview-player-evaluation-v1" --archive "$archive" --sequence "$sequence" \
  --vitpose-engine "$vitpose_engine" --clip-engine "$clip_engine" --clip 028 --output "$out"
```

028/cam3 は両経路計10,863 crop、004/cam3 は計4,367 crop。#2363 の全件壁時計から ViTPose と CLIP 部分を15,230 cropに換算すると約2分半相当で、媒体decode、資産検証、CPU追跡、保存と描画の時間が加わる。#2363 の単体計測の VRAM 最大増分は ViTPose 約1.66 GiB、CLIP 約0.43 GiB。入力を2経路で切り替えながらモデルを一種類ずつ実行する。 [#2363 の計測内訳](../run-i2363-trt-player-video/README.md#時間と資源)

## 固定6 clipの結果と採用判断

共通 score ≥0.50 の全体 R50/R75 はTAQ PT16が75.96%/17.46%、MeMOTR TRT16が21.11%/7.54%、Co-DINO ViT-L PT16が97.71%/48.72%だった。交差での独立boxはnative trackのTAQが220/521、MeMOTR TRT16が25/521、Co-DINOの検出が333/521。MeMOTR TRT16のID一貫性90.93%は対応済み5,546点についての値。 [精度と時系列診断](RESULTS.md)

連続入力の適格wall P50はTAQ PT16 87.38、MeMOTR TRT16 68.69、RF-DETR-L TRT16 26.34 ms/frame。RF-DETR-L TRT16は全体R50・R75と小人物R50も両時系列モデルを上回った。MeMOTRのTRT16化はPT16比で速度とVRAMを改善した。今回の精度と速度の組み合わせには、標準の検出器やtrackerをTAQ・MeMOTRへ置き換える根拠が得られなかった。 [同一jobのPareto・VRAM](followup/pareto.json)

確認した接続範囲は cam3 の選別後 COCO17 観測まで。4視点の人物対応から3D再構成への置換効果は未検証。 [1視点の接続結果](#代表1視点の接続結果)
