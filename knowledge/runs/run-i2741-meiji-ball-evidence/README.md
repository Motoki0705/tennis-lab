# Meiji-4cam ボール検出証拠と目視監査の事前規則

対象は [#2741](https://github.com/Motoki0705/tennis-lab/issues/2741) の `meiji_4cam/video_000` 全69 clip、cam0–3。元の構造化datasetを読み取り、専用storeに `ball_detection/{camera}` と現行 `ball_points/{camera}` を保存する。各nodeは標準component、入力assembler、artifact codecを使う。検出器は `pipeline.yaml` の既定ConvNeXt T8、FP32、288×512、batch 4、stride 4、backfill、窓中心順、subpixelあり、score ≥ 0.5。native heatmap、最大8候補、5×5 patchと窓の出自を保存する。checkpointと設定ファイルのSHA-256は [再生スクリプト](replay_evidence.py) に固定した。既存実測の同じ検出器はCUDA allocatorのピークが allocated 1.367 GiB、reserved 2.010 GiBだったため、共有GPUの `half` 枠を使う。 [元動画での計測記録](../../nodes/tennis_scene/000043-run-scene-x3d-dpt-20261116.md)

共有queueのcheckoutと `TENNIS_RUN_ID` から起動する。出力の `replay-inputs.json` に入力媒体のSHA-256、元フレーム軸、解決済み検出設定を記録する。 `attempts/<job-id>/progress.json` は完了clipとcomponent参照を保持し、 `recording.json` は経過時間、ピークRSS、CUDA allocatorのピークと採取できた場合のNVMLメモリを記録する。台数・clip数・入力不一致で停止する。初回の全件成功判定と候補診断はqueue完了後に行う。

## 監査subsetの抽出

固定する入力はmultiview-v3〜v5の共通47/11/11分割、外部2D参照（clip_012/015/026は承認済みrev1を使用）、multiview-v4と同じイベントラベル、同一検出器のgate前heatmapと候補である。 `select_audit_subset.py` は検出artifactのevidenceだけを読み、保存heatmapを元のargmax・subpixel decoder・W−1/H−1変換で元画素に戻す。外部2D参照は別AIツール由来で、目視判定でも映像上の確認を記録する。

valとtestを独立に処理し、1件を `(clip_id, camera, 0始まりの元frame)` とする。seedは42。各poolでは `SHA-256([seed, split, pool, clip_id, camera, frame])` の辞書順で無作為順を固定する。スクリプトのJSONシリアライズを使う。以下の順に重複なしで各75件、計300件を抽出する。

1. 全camera-frameからの無作為抽出。
2. イベント近傍。 `events` に含まれるshot/bounce/netの中心±3 frameをclip端で切り、全4 cameraを対象に各25件。ある種別が足りない場合は残りのイベント近傍全体から補う。フレーム幅はラベルのuncertaintyで広げない。
3. rawと外部2D参照の不一致。参照が画像内で、raw score ≥0.5かつユークリッド距離がFHD相当20 px超、または参照が `observed` かつraw score <0.5。FHD相当値は元画像対角長/FHD対角長で換算する。
4. 外部2D参照が `estimated` または `candidate_supported`。画面外を示したケースも含める。

各層の不足を全体の未選択例から補い、実件数と重なっていた適格条件をprivate keyに残す。母集団の無作為標本は第1層の75件で、全300件の結果は層別に扱う。抽出は比較方式の採否・座標・設定と独立に固定する。

## 目視シートの仕様

- ケースを匿名IDで並べ、AI目視には映像・匿名の印・回答仕様だけを渡す。抽出層、split、適格条件、印の出自は `private-key.json` に保持する。参照statusとscoreは元の入力データで確認できる。
- 画像内の外部2D参照と、閾値前raw argmax＋最大7個のnative局所peakを同じ見た目の輪郭と文字で表示する。同じnative cellのpeakは重ねず、同一座標の印は共有する。文字順はケースごとにseed 42のハッシュで混ぜる。 `render-input.json` には映像位置と匿名の印だけを含める。
- t=0の全体縮小画像に拡大範囲を示す。印の和集合に48元画素の余白を加えて画像内で切り出す。最大320×240元画素の範囲に収まる印は同じタイルにまとめ、離れた印は追加タイルで覆う。2倍の最近傍拡大で中心の細部を示し、同じ切り出しの無印t=0も添える。−2、−1、+1、+2 frameは同じ範囲と全体縮小を無印で添える。clip端で取得できない文脈は欠けたframeとして明示する。
- 回答はケースごとに「球の印（文字）」「別の位置（元画像の x, y）」「見えない」「画面外」「判断不能」のいずれかを記録する。拡大画像の原点・倍率を残し、別座標を元画像へ戻せるようにする。見えない・画面外・判断不能を個別に保持し、元動画に基づく根拠を短く添える。回答を固定した後に印のprivate keyと照合する。

## 実装時の検証

既存pytestで保存した窓の整合、閾値の境界、棄却・補完の観測マスク、独立したclip storeへの書き込みを検証する。同梱のCPUテストでは抽出順と不足の再現性、イベント窓のclip端、FHD閾値の換算、無効候補とargmax重複の除外を確認する。実動画の検出と全件hash監査は別に記録する。

## 入力と来歴の照合

### 分割と元映像

multiview-v3〜v5の割当と #2600 の保存済み割当がseed 42の47/11/11で一致した。全276本の元画素MP4のSHA-256をベンチマークの値と照合し、ffprobeで元解像度・FPS・フレーム数を確認した。各クリップの4台を同じ分割に割り当てた。元収録におけるクリップの時間区間と各カメラの元フレーム範囲は互いに重ならず、最短のクリップ間隔は7.338秒だった。開始前の得点状態が分割をまたいで一致する2組は、デュースとアドバンテージを繰り返した区間だった。69クリップの得点連鎖を実際の勝者と既存の軟式得点規則で再計算して照合した。 [分割の確定 #2605](https://github.com/Motoki0705/tennis-lab/issues/2605) · [#2600 の使用split](../group-i2600-motion-fusion/dataset.json)

既存のtestには #2542 のイベント採点用6クリップが含まれ、#2600 は固定test全11クリップと、その6クリップの独立ラベルで採点済み。 #2637 は4cam全69クリップの外部2D参照とRGBを用いて球像を計測済み。今回のtestは同一収録内の既使用splitとして扱い、selectorの設定選択はvalに限定する。 [#2542の採点区分](../../nodes/tennis_scene/000096-run-i2542-meiji-ball-events.md) · [#2600の結果](https://github.com/Motoki0705/tennis-lab/issues/2600) · [#2637の球像計測](../../nodes/ball_detection/000097-run-i2637-ball-image-difficulty.md)

### 外部2D参照とイベント

初版69 JSONはChatGPTから取得した別AIツールの出力として来歴を確認し、保存したZIPの全メンバーSHA-256と照合した。初版の生成モデル名と実行IDは未確認。初版での `observed` は軌道と整合する画像内の移動blob、`interpolated` は短い間隙の補間、`candidate_supported` は画像候補に近い推定、`estimated` は疎な観測や軌道に基づく推定である。評価には外部2D参照として使い、実際に球像を確認できるかは別のAI目視subsetで記録する。 [初版とrev1の来歴](../run-i2637-ball-image-difficulty/provenance.json)

clip_012（val）、015・026（train）は映像確認と4視点の3D整合で修正されたrev1を採用し、承認済み3ファイルのSHA-256と一致した。位置変更は順に2,101、3,312、5,043 camera-frame。採用版全体184,912 camera-frameのstatusは observed 124,268、interpolated 6,200、candidate_supported 6,320、estimated 48,124。各JSONのclip・camera・寸法、FPS、全frame数と0始まりのフレーム連番を照合した。clip_065の4台では既存importerが許容するファイル名末尾の `(1)` も確認した。外部JSONには動画SHA-256とPTSがないため、別manifestで照合に使った媒体と参照を固定した。イベントはmultiview-v4のv2 JSONとschemaに照合し、元のv1注釈SHA-256をv3 manifestに結び付けた。 [rev1受入](https://github.com/Motoki0705/tennis-lab/issues/1739#issuecomment-7131999600) · [イベントv2の記録](../../nodes/tennis_scene/000108-run-i2733-meiji-event-labels-v4.md)

### 検出器の学習

i935の学習時SHA-256に一致する `ball-mix-v1` の保存メタデータを使用した。TrackNet／Meiji／chat_annotationを等比率で混合し、Meiji valのrecall@8でepoch 9を選んだ。Meijiの収録は3camの `video_002` が学習24 clip、`video_000` がcheckpoint選定12 clip、`video_001` が旧holdout 21 clip。初期重みft-e13の学習と選定はTrackNetのgame1–8とgame9、当時のtestはgame10。 [i935の選択根拠](../run-i935-mixed-ft-val-recall-s42-r16-20260929/selection.json) · [ft-e13の実行記録](../../nodes/ball_detection/000009-run-i618-convnext-v2-ft.md)

4cam全276映像と学習store全429行の媒体SHA-256の一致は0件。3camの9元動画と4camの4元動画をffprobeし、元ファイル・収録時期・尺の違いを確認した。4camの最も早いコンテナ作成時刻もi935混合FTの終了から39日以上後だった。保存来歴上、学習・checkpoint選定にこの4cam収録のどの区間も含まれない。素材の再エンコードを探索する画像照合は対象外で、判定の根拠は保存メタデータ、実ファイルのhash、収録来歴である。

### CPUの再現

`OUT` は専用の再生出力先、`TRAINING_METADATA` は `ball-mix-v2/provenance/ball-mix-v1-metadata.json` の保存場所、`DATA_ROOT` は元のDATA rootの絶対パス。

```bash
run=knowledge/runs/run-i2741-meiji-ball-evidence
PYTHONPATH=. .venv/bin/python -B "$run/audit_inputs.py" \
  --data-root "$DATA_ROOT" --output "$OUT/input-manifest.json"
PYTHONPATH=. .venv/bin/python -B "$run/audit_lineage.py" \
  --input-manifest "$OUT/input-manifest.json" --archived-training-metadata "$TRAINING_METADATA" \
  --output "$OUT/training-annotation-lineage.json"
PYTHONPATH=. .venv/bin/python -B "$run/select_audit_subset.py" \
  --input-manifest "$OUT/input-manifest.json" --evidence-root "$OUT" --output "$OUT/visual-subset"
```

GPU完了後に `replay-inputs.json` と `input-manifest.json` を突き合わせ、全clip・cameraの検出artifactと配列hashを確定する。目視subsetの生成は、その検出証拠に対して行う。

初回の入力監査は62.34秒・ピークRSS 1,041,136 KiB、来歴照合は38.86秒・1,042,456 KiBで終了値0。保存したCPU成果物のSHA-256を次に示す。

- `input-manifest.json` `fcbe86a3718b3622b5d25d44837f5ec0f470b2509f4e414ea28223cd90fd95c8`
- `training-annotation-lineage.json` `39d1769a4e067d94945ff5bee48f16c27c92d1920d93242e281a430b600b990a`
