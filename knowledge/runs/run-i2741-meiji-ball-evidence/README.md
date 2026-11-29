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

各層の不足を全体の未選択例から補い、実件数と重なっていた適格条件をprivate keyに残す。層別に集計し、約300件を同じ分布の無作為標本として扱う場合は第1層を用いる。抽出は比較方式の採否・座標・設定と独立に固定する。

## 目視シートの仕様

- ケースを匿名IDで並べ、シートに抽出層、split、参照status、score、順位、イベント種別、方式の結果を表示しない。抽出の根拠と印の出自は `private-key.json` に保持し、AI目視にはレンダリングしたシートと回答仕様だけを渡す。
- 画像内の外部2D参照と、閾値前raw argmax＋最大7個のnative局所peakを同じ見た目の輪郭と文字で表示する。同じnative cellのpeakは重ねず、同一座標の印は共有する。文字順はケースごとにseed 42のハッシュで混ぜる。 `render-input.json` には映像位置と匿名の印だけを含める。
- t=0の全体縮小画像に拡大範囲を示す。和集合の周囲を原画像座標で拡大し、印が離れて単一の切り出しで十分に拡大できないときは複数タイルに分け、全印をカバーする。印で隠れる細部を確かめられるよう同じ切り出しの無印t=0も添える。−2、−1、+1、+2 frameは同じ範囲を無印で添えて時系列を示す。clip端で取得できない文脈は欠けたframeとして明示する。
- 回答はケースごとに「球の印（文字）」「別の位置（元画像の x, y）」「見えない」「画面外」「判断不能」のいずれかを記録する。拡大画像の原点・倍率を残し、別座標を元画像へ戻せるようにする。見えない・画面外・判断不能を個別に保持し、元動画に基づく根拠を短く添える。回答を固定した後に印のprivate keyと照合する。

## 実装時の検証

既存pytestで保存した窓の整合、閾値の境界、棄却・補完の観測マスク、独立したclip storeへの書き込みを検証する。同梱のCPUテストでは抽出順と不足の再現性、イベント窓のclip端、FHD閾値の換算、無効候補とargmax重複の除外を確認する。実動画の検出と全件hash監査は別に記録する。
