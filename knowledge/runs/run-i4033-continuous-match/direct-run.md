# 先頭3クリップの固定校正による通し実行

実装 `21e2b5a8b601af27a146942a4248ad8b45ab8dbd` で、連続する `clip_000`〜`clip_002` を元動画から1回で処理した。専用GPUキューでの実測は10,267.922秒（2時間51分8秒）。既定の `reviewed_sequence` と `--strict` で、25段を完了して目録を公開し、終了原因を保存した後にレビュー待ちで終了した。キューの状態は `failed`、入口の終了値は人の入力待ちを表す3。 [実装PR #4126](https://github.com/Motoki0705/tennis-lab/pull/4126) · [段の状態、ログと成果物のSHA-256](direct-evidence.json)

- 停止段は `positioning`、理由は `No point outcome has a human review`。画面には `Save human_annotation/point_outcome_review.json with the point outcome review tool and rerun the same command` と表示された。
- 人が付けたスコア3点は試合開始から連続し、2箇所の接続が一致した。取り込み、打者22件、幾何、選手IDと終了原因の保存が完了した。終了原因3件は `ai_draft`。人のレビュー済み統計はレビュー後に生成される。
- 目録のSHA-256は `40b7c5c525150afdcd4a97f2c9cc321839c306b0d91065d66975ce113f6c21b9`。 `verify_match_manifest` で1,144ファイルを照合した（247秒）。物理ファイルはチェックサム一覧自身を含め1,145、公開ルートからの参照外ファイルとロックファイルは各0。元の目録・チェックサム一覧と人手入力を含む7ファイルも、開始時のSHA-256と一致した。
- 既定モードと明示したAIモードは別々の専用PostgreSQLを作成した。両方で受領記録の状態 `removed` と、記録されたコンテナとボリュームの消去を `docker inspect` で照合した。

## 人のレビューを保存した後の再開

人が3ポイントの現在の判定を確認し、保存したレビューを公開側に置いた。実装 `21e2b5a8b601af27a146942a4248ad8b45ab8dbd` と同じ引数・環境・出力先で、共有キューから下記の試合コマンドを1回再実行した。`manifest: reused`、終了値0、入口の所要882.330秒。統計は `outputs/issue-4033/continuous-3clips-direct-21e2b5a8b6/statistics/reviewed_sequence/statistics.json` に保存した。 [再開ログと出力のハッシュ](reviewed-resume.json)

| 分析の段 | 所要秒 | 結果 |
| --- | ---: | --- |
| スキーマ / 移行 | 3.856 / 4.201 | 専用DBに作成 |
| 取り込み監査 | 5.489 | 前回の受領記録を再利用。秒数は前回の実行 |
| 取り込み / 打者 / 幾何 / 選手ID | 4.567 / 8.850 / 5.156 / 4.511 | 再構築 |
| 終了原因 / ポジショニング / 統計 | 5.579 / 4.978 / 16.101 | 完了 |

| セル状態 | 人のレビュー後 | AIモードの参照 | 差 |
| --- | ---: | ---: | ---: |
| `complete` | 297 | 95 | +202 |
| `partial` | 467 | 228 | +239 |
| `unavailable` | 2,476 | 2,809 | −333 |
| 計 | 3,240 | 3,132 | +108 |

`outcome-gt.json` の `label_source_kinds` は `human_reviewed` が3件。統計の `outcome_gt_policy` と `input_policy` は同じ終了原因のダイジェストと、高信頼を要求する既定条件を記録した。2件の `point_results` は `terminal_cause_source: outcome_gt` と `outcome_gt_label_source_kind: human_reviewed` を持つ。1件は信頼度が `medium` のため `terminal_gt_below_min_confidence` で終了原因を保留した。

公開目録の1,144件を再照合し、実行前後で変わった公開ファイルは `SHA256SUMS` だけだった。差分は人が保存したレビューの1行。公開側に保存されたレビューのバイト列、作業コピーの空のレビュー、再構成の進捗記録は一致した。元試合は36,606ファイルのメタデータと、目録・チェックサム一覧・人手入力を含む7ファイルのSHA-256が一致した。新しい専用DBのコンテナとボリュームの片付けを `docker inspect` で確かめた。

## 固定校正・多視点追跡の確認

`prepare_geometry` は共有コートの再投影とドリフト、ボール由来の共有コート向き、固定校正のチェックサムを確かめる。AI注釈から公開まで、同じカメラ順・半回転・行列と、ボール注釈の参照を照合する。採用した選手の3D関節は、多視点候補の再投影と観測の支持条件で検査する。 [準備の実装](https://github.com/Motoki0705/tennis-lab/blob/21e2b5a8b601af27a146942a4248ad8b45ab8dbd/src/tennis_scene/pipeline/imports/external_ball_geometry.py#L125) · [多視点への入力照合](https://github.com/Motoki0705/tennis-lab/blob/21e2b5a8b601af27a146942a4248ad8b45ab8dbd/src/tennis_scene/match_pipeline/reconstruction.py#L127)

以前の実行で保存した観測・校正・追跡と、映像のSHA-256が一致した保存済みボール座標を使って、準備と選手入力をCPUで再現した（11.95秒）。3クリップ共通の半回転は `[false, false, true, true]`。カメラ順の校正再投影RMSEは0.393、0.599、0.458、0.140 pxだった。全視点で共有コートを採用し、`clip_002` のドリフトは2視点が `ok`、2視点が既定の `warning` だった。

| クリップ | 前の位置合わせ行列との差の最大 | 採用ID | 再投影残差のP95 / 最大（px） |
| --- | ---: | --- | ---: |
| `clip_000` | 0 | 0、1、3、6 | 7.116 / 23.961 |
| `clip_001` | 0 | 0、1、3、7 | 8.041 / 23.992 |
| `clip_002` | 前の実行は位置合わせ前に停止 | 0、1、2、6 | 8.590 / 23.999 |

単独の `multiview_scene` は、配備済み試合の保存世代も読み取る。今回の入口は、ボールと校正の束を共通の入力形式で渡し、全クリップで多視点追跡の採用選手を使う。 [保存世代の読み出し](https://github.com/Motoki0705/tennis-lab/blob/21e2b5a8b601af27a146942a4248ad8b45ab8dbd/src/tennis_scene/multiview_scene/publication.py#L55)

## 段とCodexの所要

| 段 | 秒 |
| --- | ---: |
| 試合入力 | 631.231 |
| 同期クリップ書き出し（000、001、002） | 66.777 / 96.828 / 259.259 |
| コート初期推定 / 共有コート・ドリフト | 233.780 / 153.374 |
| 人物・球の観測 / 共有コート向き | 3,196.629 / 0.626 |
| 3D候補と追跡（000、001、002） | 9.617 / 14.022 / 34.200 |
| 固定校正からの準備（000、001、002） | 0.408 / 0.374 / 0.675 |
| ボール三角測量（000、001、002） | 0.883 / 1.164 / 1.494 |
| 多視点の身体復元 / シーン採用 | 310.302 / 43.524 |
| イベント反映 / 匿名選手ID連結 / 目録 | 42.939 / 57.272 / 261.830 |
| 分析のスキーマ / 移行 / 取り込み監査 / 取り込み | 4.311 / 4.541 / 5.489 / 4.967 |
| 打者 / 幾何 / 選手ID / 終了原因 | 5.015 / 5.256 / 4.957 / 5.807 |

3クリップの注釈は並行実行した。モデルは `gpt-6.1-sol`、effortは `max`。入力欄はキャッシュ済み入力を含み、出力欄は推論トークンを含む。

| クリップ | フレーム | 試行 | Codex秒 / 段の秒 | 入力 / キャッシュ済み | 出力 / 推論 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clip_000` | 356 | 1 | 1,653.277 / 1,658.541 | 11,464,102 / 11,227,136 | 52,316 / 34,251 |
| `clip_001` | 561 | 1 | 2,399.308 / 2,404.955 | 15,939,684 / 15,560,576 | 70,478 / 45,884 |
| `clip_002` | 1,516 | 1 | 4,445.191 / 4,452.766 | 28,762,736 / 28,100,352 | 132,940 / 78,857 |

完了ログ3本の366コマンドで、既存注釈と旧作業先への参照は0件。システムコマンドとデバイスを除く絶対パスや `../` の参照も0件だった。既存の一時注釈ファイルの変更と、完了後に残ったクリップ別作業ディレクトリは各0件。 `/tmp` と `/var/tmp` の開始前後の差は、注釈終了後に別セッションのゼロバイトファイル2件のmtimeが変わったものだった。公開記録には集計とログのハッシュを保存した。 [監査の内訳](direct-evidence.json)

## 既存注釈との比較

4視点×3クリップの同期映像のSHA-256と時間軸が一致した。イベントは同種別または同細分類で、最大15フレーム差の一対一対応を集計した。ボールの差は両方に有効な座標があるフレームを使った。

| クリップ | 有効な球3Dフレーム 既存 → 今回 | イベント種別 / 細分類の一致 | 終了原因 | サーブ試行 | 勝者A/Bとコート側 |
| --- | ---: | ---: | --- | --- | --- |
| `clip_000` | 356 → 263 | 7/7 / 6/7 | `net_error` 一致 | 一致 | A、正側で一致 |
| `clip_001` | 561 → 541 | 11/11 / 10/11 | `unreturned`、詳細 `rally_untouched` 一致 | 一致 | B、負側で一致 |
| `clip_002` | 1,516 → 972 | 20/20 / 15/20 | `out_long` 一致 | 2試行。今回の第1球は `fault: long`、第2球は `in`。既存は第1球 `unknown`、次の成功球の番号なし | B、負側で一致 |

`clip_002` では全視点で `no_active_ball` 544フレームを記録した。球位置の差の中央値はcam0から順に0.391、0.328、0.350、2.541 px、P95は13.066、23.885、16.617、44.956 px。cam3では935フレームで両座標が揃い、差が10 pxを超えた割合は30.27%。勝者A/Bは人のスコアで確定した値で、AIが推定したサーバー側・レシーバー側の勝ちと整合した。終了原因は準備済みの画面から人がレビューする。 [全クリップ・全視点の比較](direct-evidence.json)

## 明示したAIモード

公開済みの同じ3クリップを、別出力の `annotated_sequence` と `--strict` で集計した（63秒、終了値0）。3件はすべて `test`。方針の指定は `strict`、方針ファイルのSHA-256は `null`。統計JSONには注釈イベント・幾何・推定した系列など、モードごとの出典が記録された。

| セル状態 | 件数 | 単一値あり | 上下限あり |
| --- | ---: | ---: | ---: |
| `complete` | 95 | 90 | 5 |
| `partial` | 228 | 218 | 10 |
| `unavailable` | 2,809 | 0 | 160 |
| 計 | 3,132 | 308 | 175 |

`partial` の主な保留理由は接触の確度不足（116セル）、3D軌道欠測（64セル）、打球の役割が未確定（45セル）。`unavailable` では接触の確度不足856、得点の起点が未確定368、3D軌道欠測319、打点の区分境界210セル。共同で付く理由をそれぞれ数えた。3点は観測され、そのうち1点の勝者が推定で確定した。AIモードでの系列推定と、人のスコアに結び付いた終了原因の草稿をそれぞれ記録した。 [統計の結果と来歴](direct-evidence.json)

## 公開構成

各クリップの `scene/components` で、出力の型・世代・ファイルを数えた。サイズは論理バイト数をMiBに丸めた値。先行入口は #3786 の公開済み試合で、000と001が今回と共通する。

| クリップ | 既存試合（種類 / 世代 / ファイル / MiB） | 先行入口（同左） | 固定校正の入口（同左） |
| --- | --- | --- | --- |
| `clip_000` | 23 / 49 / 545 / 756.53 | 25 / 58 / 731 / 1,197.19 | 17 / 30 / 360 / 407.52 |
| `clip_001` | 23 / 49 / 545 / 1,165.32 | 25 / 58 / 731 / 1,862.75 | 17 / 30 / 360 / 635.87 |
| `clip_002` | 17 / 30 / 360 / 1,713.96 | 対象外 | 17 / 30 / 360 / 1,714.01 |

先行入口の000と001が持っていた `ball_detection` 4件と `ball_points` 4件は、コート向きの根拠として作業先に保持し、公開側は各0件。 `scene_assembly` は3世代から2世代になり、ボールだけの引き渡しと採用済みのシーンが残る。000と001ではカメラ別追跡・選抜・poseとカメラ間選手対応の世代が減り、固定校正の `external_ball_camera_geometry` が加わった。002は既存試合と種類・世代・ファイル数が一致した。既存試合の構成もそろえる場合は、旧世代を持つ55クリップの参照を調べ、公開と統計を再検証する作業が要る。 [要素別の世代、ファイル数、バイト数](direct-evidence.json)

## 人のレビューと同じコマンドでの再開

保存済みの画面は `outputs/issue-4033/continuous-3clips-direct-21e2b5a8b6/point-outcome-review/index.html`。3クリップを確認し、「レビューJSONを保存」で得たファイルを次の生成先に置く。既存の `data/tennis_multiview/matches/match_001` は入力として使う。

```text
outputs/issue-4033/continuous-3clips-direct-21e2b5a8b6/reconstruction/match_001/human_annotation/point_outcome_review.json
```

レビュー画面を新たに用意する場合の実行コマンドを示す。`REVIEW_OUTPUT` は空いている出力先。`RUN` は通し実行の出力先。

```bash
.venv/bin/python -m src.tennis_scene.human_annotation.point_outcome_review \
  --match-directory "$RUN/reconstruction/match_001" --output "$REVIEW_OUTPUT"
```

レビュー保存後、実装版・出力先・実行環境をそろえて、共有キュー経由で開始時と同じコマンドを実行する。再開時には照合済みの再構成を読み、保存されたレビューをチェックサムに反映する。 `cleanup` で片付けたDBは専用インスタンスを作り直す。 `ASSETS_ROOT` と `TENNIS_LAB_DINO_EXTENSION` は実行に使った固定モデルの配置を指定し、分析用Pythonパッケージを含む同じ環境で起動する。

```bash
TENNIS_MATCH_STAGE_TIMEOUT_SECONDS=14400 \
  .venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_001 \
  --output "$RUN/reconstruction/match_001" --players-per-side 2 \
  --annotation-parallel 3 --export-fps 59.94005994005994 --external-assets "$ASSETS_ROOT" \
  --clip clip_000 --clip clip_001 --clip clip_002 \
  --statistics-output "$RUN/statistics" --statistics-database cleanup --strict
```

明示したAIモードの参考集計は次のコマンドで実行した。

```bash
.venv/bin/python -m src.tennis_scene.analytics match-build run "$RUN/reconstruction/match_001" \
  --output "$RUN/statistics-annotated-reference" --database cleanup --mode annotated_sequence --strict
```

チェックサム検証は `verify_match_manifest` を生成試合に適用した。既存注釈との比較は `RECORD` にこの記録ディレクトリを置き、固定した実装版から実行した。

```bash
.venv/bin/python "$RECORD/diagnosis/compare_direct_match.py" \
  data/tennis_multiview/matches/match_001 "$RUN/reconstruction/match_001" \
  --progress "$RUN/reconstruction/.match_001-build/progress.json" --report "$OUT/comparison.json"
```

`FAILED_WORKSPACE` に前の実行の `.match_001-build`、`CPU_OUT` に新しい保管先を指定すると、保存した準備・採用選手のCPU照合を再現できる。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH="$PWD" .venv/bin/python "$RECORD/diagnosis/replay_direct_geometry.py" \
  "$FAILED_WORKSPACE" data/tennis_multiview/matches/match_001 "$CPU_OUT"
```
