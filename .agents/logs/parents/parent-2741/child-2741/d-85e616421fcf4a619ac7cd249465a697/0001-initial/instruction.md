# #2741 data: 検出証拠の生成と来歴監査、AI目視監査subset

複数ターンで進める。このターンは1〜4を行い、GPU jobの待機を宣言して終える。

## このターン

1. **検出器の固定**: 既定の `ball_detection/i935-mixed-ft-s42-epoch09.ckpt`（ConvNeXt T8）と `pipeline.yaml` の `ball_detection` 設定を使い、実ファイルのSHA-256と設定を記録する。他のdetectorを比較軸に足さない。
2. **GPU job**: Meiji-4cam `video_000` の全69clip×4camで `ball_detection`（gate前のnative heatmap・最大8候補・patch・窓の出自を含むevidence）と `ball_points`（current）を実行する。この案件専用の新しいstore/datasetに出力し、i2363 dataset・benchmarks（multiview-v3〜v5）・`data/` の既存ファイルを変更しない。training queueに `add` する（worktreeのcwdから、`TRAINING_QUEUE_DIR` はメインcheckoutの `.training_queue/`、データ・出力は絶対パス、`--provider codex --issue 2741`）。queue workerは起動しない（親が稼働を確認済み）。資源は検出器の実測に合わせて `half` か `all` を選ぶ。所要時間・ピークRAM/VRAMを残す。
3. **来歴監査**（GPU jobの実行中にCPUで行う）:
   - 外部ボールJSON: 別AIツール製であること、status定義、rev1の3clip（AI目視と3D整合で修正）、clip/camera/frame数[local path]、動画・注釈・入力cacheのhash manifest。`observed` を独立した人手GTと呼ばない。
   - split: multiview-v3〜v5の固定47/11/11（seed 42）を照合し、元動画の時間重複・同一ポイントの混入を確かめてmanifestを固定する。4cameraを独立サンプルとして分けない。既存testの利用履歴を開示する。
   - 検出器の学習データ: i935混合FT（sources `tracknet:meiji:chat_annotation`）と、その初期重み（ft-e13）の学習・checkpoint選択に使ったMeijiのデータが、Meiji-4cam `video_000` の各clipと同じ収録・時間を含むかを確かめる。
4. **監査subsetの抽出規則を先に固定する**: 比較方式（C/W/G）の出力が存在する前に、規則・seed・生成スクリプトをcommitする。全方式に共通の入力だけで決める（外部参照、raw検出、イベントラベル）。val/testそれぞれ約300 camera-frame、層は (a) 無作為、(b) shot/bounce/netの±3frame、(c) raw top1と外部参照がFHD相当20px超ずれる・外部参照observedでraw欠測、(d) 外部参照がestimated/candidate_supported。目視用シートの設計も決める: 外部参照とraw top-8候補の和集合の周囲を拡大し、印は出自を隠して順序を混ぜる。回答は「どの印が球か／別の位置（座標）[local path]」。全体の縮小画像と±2frameの文脈を付ける。

完了したら、GPU jobのIDを `kind: "queue"` で宣言して終える。

## 次のターン（GPU job完了後に親が再開する）

evidenceの完全性（69×4、frame数、hash）、NMS先頭とargmaxの一致監査、valの候補recall@1/@8・raw誤検出のうちtop-8に正解が残る割合・currentの誤棄却とLOESSによる変位の診断、固定規則による監査subsetの生成、目視シートでのAI目視監査（比較方式の出力は見ない）、記録専用PR（knowledge）を行う。この部分の詳細は再開時に指示する。

## 受け渡し

監査の結論・出力先の絶対パス・commitは最終メッセージで報告する。このターンでPRを作るかは任せる（作る場合は記録専用、`Refs #2741`）。

## #2741 の分担（同時に3担当が動く）

#2741（issue:standalone、正式な子なし）を3担当で並行に進める。担当外の作業は重複させず、必要な前提は親へ返す。

| 担当 | 範囲 |
|---|---|
| primary | 観測選択strategy（current/wasb/tracklet_dp、K=1/8、方向転換遷移on/off）をtennis_sceneへ実装するPR |
| eval | 4view・4fold LOCOと指標の評価基盤、校正・共有向きの来歴監査のPR |
| data | Meiji-4cam全69clip×4camの検出証拠（GPU）とcurrent再生、注釈・split・検出器学習データの来歴監査、AI目視監査subset |

主要7条件の比較実験・val探索・test評価・動画・最終knowledge記録は後段で別に依頼する。いずれの担当も本番既定（`ball_points.method` 等）を切り替えない。PRは日本語で、#2741を閉じず `Refs #2741` とする。

人間の合意（2026-11-29）: 外部ボールJSONは別AIツール製で独立の人手正解ではないため「外部2D参照」と表記し、予測比較の前に固定規則で選んだval/testのcamera-frameをAI目視で確かめた独立監査subsetでも主な結論を確認する。監査の目視には比較方式（C/W/G）の出力を見せない。
