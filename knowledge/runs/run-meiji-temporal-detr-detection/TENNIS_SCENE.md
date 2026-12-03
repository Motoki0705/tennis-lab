# Tennis Scene への接続

標準経路の人物検出と追跡は camera ごとに独立する。比較 run の stride 1 sidecar は全元フレームと camera 内の ID を保持する。これを使う実験経路は下記の2通り。標準 recipe では検出、ViTPose、CLIP、StrongSORT++／AFLink／GSI、コート上の選手選別、視点間対応の順に進む。 [標準経路](../../../src/tennis_scene/pipeline/README.md#処理単位) · [person_tracking](../../../src/tasks/person_tracking/README.md)

## 検出段だけを置き換える

時系列 decoder の人物行を、元ピクセルの `xyxy` と `float32` score の `person_detections` v2 に変換する。camera と clip を固定し、空フレームも含めて全 T フレームの `frame_offsets`（`int64[T+1]`）と昇順で一意の `source_rows` を作る。保存済みの標準 stride 1 sidecar から公式閾値 score ≥0.80 の行を選び、sidecar のフレーム内 query 行と変換後の行の対応を保存する。 [検出 v2 実装](../../../src/tennis_scene/pipeline/components/people/person_detection.py) · [接続の実行入口](scene_connection.py)

ViTPose と CLIP を新しい検出行から生成し、既存 tracker を使う。pose と外観は検出と同じ camera・frame offset・元行 ID が必要。画像外まで伸びる box の crop は既存の各 extractor の座標処理と無効 crop の扱いに従う。ViTPose の COCO17 は `(N,17,3)`（元ピクセルの座標と joint confidence）、外観は既定 CLIP の `(N,1280)`、有効行は L2 正規化し、無効行は zero と mask で保持する。従来の検出結果を元にした特徴は、新しい行や crop と一致する場合に限って再利用できる。この経路で標準追跡を固定した検出器置換の効果を測る。 [特徴の対応検査](../../../src/tennis_scene/pipeline/components/people/person_features.py) · [CPU 追跡](../../../src/tennis_scene/pipeline/components/people/person_tracking.py)

## 検出と追跡を置き換える

native ID を camera-local の `int64` ID として `person_tracks` v7 に写し、`boxes_xyxy[P,T,4]` と `observed[P,T]` を作る。各 track の初期 `source_track_ids` はその ID だけを持つ。 `origin=0` の行を実観測とし、保持・予測・不明は `observed=False` とする。 `raw_index` はフレーム内の decoder 行番号なので、対応する observed box が使うフレームと crop を確認してから、全系列で一意の `TrackEvidence.detection_rows` に変換する。対応が証明できない current-decoder 行の pose・外観は、その観測 box を使って計算し、出典を記録する。未観測の evidence 行番号は `-1`、pose と埋め込みは zero、mask は false。 [追跡 v7 契約](../../../src/tennis_scene/pipeline/components/people/person_tracking.py) · [TrackEvidence の契約](../../../src/tasks/person_tracking/sequence.py)

この経路では native tracker がカメラ内の ID を作り、StrongSORT++／AFLink／GSI の代わりに v7 成果物を供給する。標準 pose 出力は選別後の v7 が持つ ViTPose evidence を参照するため、ID と BBox だけの成果物では下流の観測が揃わない。コート上の選手選別と calibrated `player_association` は独立した段として使う。視点をまたぐ同一性は `player_association` がカメラ幾何・side・外観から求める。 [選手選別](../../../src/tennis_scene/pipeline/components/people/player_selection.py) · [観測 pose](../../../src/tennis_scene/pipeline/components/people/pose_estimation.py) · [視点間対応](../../../src/tennis_scene/pipeline/components/people/identity.py)

## 代表の検証候補

#2636 が保存した `004/cam3 f282` と `028/cam3 f641` は、二人を同じ box が囲み、片方の独立 box が途切れた時点。実験時は4視点の元媒体と校正・選別・対応設定を固定して、元の停止を再現してから、検出置換と検出＋追跡置換を個別に比較する。独立 box と ID の前後、各選手の選別残存、各4人の同一性と2視点以上での観測、停止段と理由、三角測量の有効観測数と再投影誤差を確認する。停止した多数の clip には選別や対応の別の要因もあるため、この2区間は局所仮説の検証対象。 [#2636 の事象](../run-meiji-stopped-clip-observations/events.json) · [停止理由と再生](../run-meiji-stopped-clip-observations/README.md)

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

両経路を既存のartifact契約に接続するには、上記の変換と特徴の計算が必要。共通 score ≥0.50 の全体 R50/R75 はTAQ PT16が75.96%/17.46%、MeMOTR TRT16が21.11%/7.54%、Co-DINO ViT-L PT16が97.71%/48.72%だった。交差での独立boxはnative trackのTAQが220/521、MeMOTR TRT16が25/521、Co-DINOの検出が333/521。MeMOTR TRT16のID一貫性90.93%は対応済み5,546点についての値で、欠測を含む3D観測の維持は評価していない。 [精度と時系列診断](RESULTS.md)

連続入力の適格wall P50はTAQ PT16 87.38、MeMOTR TRT16 68.69、RF-DETR-L TRT16 26.34 ms/frame。RF-DETR-L TRT16は全体R50・R75と小人物R50も両時系列モデルを上回った。MeMOTRのTRT16化はPT16比で速度とVRAMを改善した。今回の精度と速度の組み合わせには、標準の検出器やtrackerをTAQ・MeMOTRへ置き換える根拠が得られなかった。 [同一jobのPareto・VRAM](followup/pareto.json)

004/cam3と028/cam3の連続25フレームを、疑似BBox、Co-DINO、TAQ PT16、MeMOTR PT16・TRT16の出力で比較した。中心フレームでMeMOTR TRT16はPT16と同じ選手の欠測を残した。ここまでにartifact契約、2D出力と時刻、局所IDを照合した。4視点のpose・選手選別・対応から3Dまでの置換検証は未実施。 [2区間の動画の保存先とSHA-256](followup/evidence.json)
