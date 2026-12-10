# clip_002 のカメラ間選手対応が停止する理由

実行した版は `42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56`。未公開の作業ディレクトリの保存済み配列と、既存の `match_001` の公開済み配列をCPUで照合した。次点の Identity 1 は、採用された多視点選手ID 1 の追跡片を主に含む。カメラごとに残った重複と、追跡がフェンス際の別の検出へ移った区間が、同一クラスタへの統合を妨げた。既存の公開試合にも同じ選手対応判定で停止した来歴がある。 [数値と来歴](association-diagnosis.json)

## 次点を作った追跡片

| カメラ | 選手候補内の追跡ID（元の追跡ID） | 足元の観測フレーム範囲［開始, 終了） | 観測数 | 多視点の採用ID 1 と同じ検出行 |
|---|---|---:|---:|---:|
| cam0 | 1（2） | [161, 1516) | 1,301 | 812 |
| cam1 | 3（5） | [2, 705) | 656 | 580 |

両カメラにまたがる1,460フレームで足元が観測され、そのうち990フレームがプレー領域内だった。領域内の位置中央値は `(x, y) = (-1.99, +11.77) m`。Identity 4 の領域内中央値 `(-2.07, +12.24) m` と同じ正側のベースライン付近にある。Identity 4 の `cam2` 追跡ID 0 は1,514観測中1,513、同 `cam0` 追跡ID 4 は535観測中533が、同じ多視点の採用ID 1 の検出行だった。

`cam0` の次点追跡はフレーム980より前の818観測のうち809が採用ID 1だった。980以降は483観測のうち3だけが同じIDの検出行だった。保存済み映像のフレーム241、550、800、1040、1250、1450の枠を照合した。前半の枠はラリー中の同じ選手に付き、後半の枠はフェンス際の別の検出に移った。後半に採用ID 1を捉えた別の枠との同時観測は482フレームあり、473フレームで枠のIoUが0だった。目視画像は作業ディレクトリに保持した。

同じカメラの重複を禁止する判定が二つのクラスタを分けた。採用構成の上限は0.2秒（11.988フレーム相当）。Identity 1 と4の候補間で `cam0` のID 1と4が482フレーム、`cam1` のID 3と4の前半片が12フレーム重なる。これらのペアは統合禁止になる。一方、次点の二片それぞれと Identity 4 の `cam2` 片の間には足元と外見の両方で支持があった。 [候補ペアの採点と重複の判定](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tasks/player_association/association/associate.py#L222-L248)

| ペア | 同時に有効な足元 | 距離中央値 | 幾何スコア | 外見cosine | 外見スコア |
|---|---:|---:|---:|---:|---:|
| 次点 cam0 ID 1 と次点 cam1 ID 3 | 497 | 0.608 m | +4.720 | 0.940 | +4.000 |
| 次点 cam0 ID 1 と Identity 4 の cam2 ID 0 | 1,301 | 1.419 m | +3.211 | 0.962 | +4.000 |
| 次点 cam1 ID 3 と Identity 4 の cam2 ID 0 | 656 | 0.528 m | +4.804 | 0.912 | +3.012 |

追跡IDの切替検査は前後15フレームの窓それぞれに8個以上の有効な足元を要求し、中央値の移動が3 mを超えた箇所で分割する。次点の `cam0` 追跡では切替前後（970〜1049）の80窓のうち60で足元不足だった。残る窓の最大は2.251 mで、全区間の最大も2.598 mだったため、切替候補は0件だった。 [足元による分割条件](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tasks/player_association/geometry/switches.py#L39-L74)

## 既存の試合との差

同期書き出し4本のSHA-256と1,516フレームの時間軸が一致した。共有コートの観測は既存版69クリップ、今回3クリップ。4カメラのコート向きはどちらも `[false, false, true, true]`。同じ検出枠の足元を両校正で逆投影した。 [校正の固定IDと差分](association-diagnosis.json)

| カメラ | 採用候補の足元差 中央値 / P95 | コート格子9点の投影差 最大 | 人物検出数 既存 → 今回 | 現行CPU処理での追跡本数 既存入力 → 今回 |
|---|---:|---:|---:|---:|
| cam0 | 0.076 / 0.157 m | 1.691 px | 15,114 → 15,153 | 28 → 27 |
| cam1 | 0.305 / 1.224 m | 3.850 px | 9,122 → 9,139 | 17 → 16 |
| cam2 | 0.086 / 0.421 m | 1.331 px | 8,321 → 8,320 | 10 → 10 |
| cam3 | 0.680 / 1.021 m | 4.918 px | 9,363 → 9,357 | 22 → 20 |

既存の採用索引に `clip_002` の旧カメラ別追跡は残っていないため、保存済みの検出・姿勢・外見の配列を同じStrongSORT++／AFLink設定で再計算した。今回の `cam0` も同じコードで再計算し、保存済みの追跡ID、枠、検出行が完全一致した。同一フレームの検出枠をIoUで対応付けた中央値は0.973〜0.981だった。既存版と今回でDINO、ViTPose、CLIP-ReIDのチェックポイントは同じで、モデル実行の来歴は既存版がTensorRT FP16、今回がエンジンを指定しない経路（DINO・ViTPose FP16、外見FP32）だった。個々のモデルや精度指定の寄与はこの保存データの比較からは分離できない。

両方のカメラ別観測をそれぞれ固定し、カメラ内選抜から先で校正だけを入れ替えた。サンプルと検出枠を照合した保存済み外見埋め込みを使用した。参照として `clip_000` と `clip_001` を再計算すると、保存済みの候補・クラスタ・選抜と一致した。

| 保存済み観測 | 校正 | 次点 / 採用境界 | 判定 |
|---|---|---:|---|
| 既存 | 既存 | 830 / 1,514 | 未決。既存の失敗来歴と一致 |
| 既存 | 今回 | 829 / 1,514 | 未決 |
| 今回 | 既存 | 990 / 1,514 | 未決 |
| 今回 | 今回 | 990 / 1,514 | 未決。今回の実行記録と一致 |

判定の閾値は50%。既存の公開シーンの生成版 `73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02` から、判定関数と採用YAMLはバイト一致した。期間中の変更はDINO／ViTPoseの前処理重畳（`fa62a65fe`）、CLIP-ReIDの正規化（`ae4cad295`、`cf29f2301`、`de3067dae`）、追跡入力のモデル宣言と試合内パスの整理。校正の差を入れ替えても停止し、観測入力を替えると次点の出現数が変わった。 [出現フレーム比の判定](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tasks/player_association/association/associate.py#L265-L283) · [採用設定](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tasks/player_association/configs/association_i964_r14_lovo_a.yaml#L13-L25)

## 入口から公開・統計への依存

1. `build_upstream_scenes` が標準経路の `scene_assembly` まで実行する。この経路の `camera_alignment` は、カメラ間選手対応済みの観測を使って選手による幾何検証を行う。この生成は `annotate_match` より手前にある。 [入口の実行順](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/match_pipeline/__main__.py#L298-L323) · [標準経路の依存](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/pipeline/recipes/standard.py#L423-L449)
2. AI注釈の変換は `camera_alignment` のカメラ中心の縦座標の符号を読む。保存済み校正に共有コートの向きを適用した行列は `clip_000`、`clip_001` で現行の対応済み行列と一致し、`clip_002` の全4カメラの符号も計算できた。ボール取り込みは保存済みの校正と位置、幾何の来歴を照合する。標準の選手シーンを持たない旧経路には、実際の失敗記録を要求する契約がある。 [注釈の利用項目](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/match_pipeline/ai_annotation.py#L716-L735) · [ボール取り込みの契約](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/pipeline/imports/external_ball_update.py#L272-L311)
3. 採用する選手と身体復元の入力は `multiview_tracking` の選抜と、元の検出・姿勢の行から組み立てる。保存済みの今回の4人（ID 0、1、2、6、コート内1,516／1,516／1,516／1,439フレーム）は、現行の採用入力への組み立てをCPUで通過した。現在の入力ローダーは `scene_assembly` から校正・位置合わせ・ボールを取り出し、カメラ順・コート向き・行列を照合する。最終統計は公開済みのシーン書き出しとイベントを読む。 [選手の採用](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/multiview_scene/inputs.py#L377-L408) · [校正・ボールの契約](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/multiview_scene/inputs.py#L291-L359) · [統計が参照する書き出し](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/analytics/ingest/match_reader.py#L90-L116)

既存版の `clip_002` では、公開された `multiview_scene_inputs` が、出現比判定で止まった記録を持つボール付きの中間シーンを参照していた。その中間シーンの依存は校正・位置合わせ・ボールの3つ。公開時の4選手は後段の多視点の選抜から供給された。 [既存版の参照IDとSHA-256](association-diagnosis.json)

## 既存69クリップの来歴と選択肢

69クリップの中間シーンを調べた。標準の選手シーンが揃ったものが55件、カメラ間対応で停止したものが13件、コート向きで停止したものが1件。出現比の同じ判定で止まった9件は `clip_002`、`clip_004`、`clip_014`、`clip_018`、`clip_023`、`clip_028`、`clip_036`、`clip_038`、`clip_039`。完了55件のうち次点がいた8件の最大は44.41%。今回の観測で実行した場合の回数は不明。

| 選択肢 | 変更とリスク | 次回の実行範囲 |
|---|---|---|
| **推奨**　試合入口で多視点追跡から最終シーンに接続 | 採用する4人を一度決め、固定した校正と共有コートの向きから注釈・ボールの材料を明示的に準備する。カメラの向き・行列、人物の採用条件、ボールの来歴を既存の検査と照合する。現行のボール取り込みは失敗来歴を要求する経路を持つため、準備用の入力契約を明示して実装し、合成映像で公開まで確かめる必要がある。 | 前段の保存済み11段を版をまたいで再利用するには別途承認した検証が必要。新規出力なら、前段の実測は4,684秒（約78分）。続いてCodex・ボール・採用4人の身体復元と公開・分析を1回。長いクリップのCodex見込みは60〜90分で、身体復元以降の所要は今回測れていない。 |
| 標準の追跡・対応でID切替を解決 | 遮蔽後の切替検出やカメラ内の重複を根拠付きで扱う。隣接選手の誤結合のリスクがあるため、不合格9件と通過例を含む既存の対応評価が必要。 | 保存済み観測による候補評価をCPUで先行可能。採用後は前段・標準の選手シーン・Codex・採用4人の身体復元と公開・分析。現行入口では実装が変わると新規出力から始める。 |

コードと実行設定の一致を要求する進捗を保存しているため、別HEADへの持ち越しは内容の照合を伴う引き継ぎが条件になる。今回の切り分けは保存済み入力のみで完了した。 [進捗の同一性検査](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/match_pipeline/progress.py#L33-L54)

## CPUでの再照合

実装版を固定したチェックアウトで、`OLD_MATCH` に公開済み `match_001`、`WORKING_MATCH` に以前の通し実行の `.match_001-build/working/match_001`、`SCRIPTS` に同梱の `diagnosis/`、`OUT` に新しい結果ディレクトリを指定する。作業ディレクトリと公開済みの試合は入力として読む。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
.venv/bin/python "$SCRIPTS/replay_saved.py" "$OLD_MATCH" "$WORKING_MATCH" "$OUT/association.json"
.venv/bin/python "$SCRIPTS/trace_tracks.py" "$OLD_MATCH" "$WORKING_MATCH" "$OUT/association.json" "$OUT/traces.json"
.venv/bin/python "$SCRIPTS/replay_tracking.py" "$OLD_MATCH" "$WORKING_MATCH" "$OUT/tracking.json"
.venv/bin/python "$SCRIPTS/replay_tracking.py" "$OLD_MATCH" "$WORKING_MATCH" "$OUT/control.json" --control
```
