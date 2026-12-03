# #2707 primary: 連続入力の評価基盤と時間方向の指標を実装する

前回の設計調査ありがとう。提案はほぼそのまま採用する。親の判断（判断ID `5f3d845b62f4462cbda7d1cee9764733`）と、このターンの範囲を伝える。

## 親が決めたこと

1. 時間方向の指標は**採点点列**（2元フレームおき）で定義する。元フレーム単位で両端を確認できる欠測runと、物理的な再出現遅延は N/A として報告する（理由を明記）。前回の定義案（欠測run・検出復帰、状態回復からの遅延、交差・独立box・重複/統合、位置・サイズの時間残差、追跡ID）を採用する。
2. 動きの大きさの層は、参照BBox中心の移動速度（平均BBox高/秒）で分け、閾値は適格26,153組の P50/P90 = **0.296 / 1.179** に固定する。交差候補は前回の定義（両選手が適格、疑似BBox同士の IoU > 0.10 が続き、中心xの左右順が反転。中心差が平均BBox高の10%以内の点は順序判定から除く）で固定する。重複・統合候補の定義も前回案で固定する。
3. 主条件は全元フレーム入力の stride 1。副条件として stride 2（29.97fps、採点フレームと一致する入力列）を PT16 で測る。runner は stride を入力列の生成で表現し、receipt に記録する。
4. 優位・同等・劣後の判定規則を事前に固定する。clip×camera×選手を単位とするクラスタbootstrap（10,000回、seed固定）で、単フレームの最良条件との Recall 差の95%CIを出す。下限 > 0 なら優位、上限 < 0 なら劣後、CI が ±1.0 ポイントの内側なら同等、どれでもなければ判定保留。Recall@0.50・Recall@0.75・小人物Recall@0.50・各難例層に同じ規則を使う。「単フレームの最良条件」の選び方（指標ごとに最良の単フレーム条件）も固定値として記録する。
5. 速度用の連続区間は前回案（`003/cam0 0–129`、`004/cam3 200–329`、`028/cam1 550–679`、各系列 reset、先頭30を状態 warm-up、後続100を定常計測、計390入力・300定常サンプル）を採用する。長系列のメモリ増加は `028/cam3` 全1,288フレームで測る。
6. 時系列モデルの native 検出出力は、lifecycle 前の decoder の全有効query（検出queryと追跡queryの両方）とする。最終track出力（ID付き）は別条件。

## ファイルの分担（assets と並行作業。衝突させない）

補助担当 `assets` が同じ run ディレクトリに `sequence_contract.py`・`taq_motr.py`・`memotr.py`・`msda.py`・`setup_env.sh`・`ASSETS.md` とそのテストを作っている（別branch `codex/parent-2707-issue-2707-assets`。終わったらあなたが統合する）。このターンではそれらのファイルを作らない。

assets が作るメモリ上の契約（`sequence_contract.py`）は次の形。永続化形式と runner はこれに合わせて設計する（runner 本体は統合後の次のターンで書いてよい。このターンでは契約に依存しない部分を先に作る）。

- `SeriesKey(clip_id, camera_id)`
- `RawRows`: `boxes_xyxy (N,4)`、`scores (N,)`、`query_kind (N,) uint8`（0=検出query、1=追跡query）— lifecycle 前の全有効query
- `TrackRows`: `boxes_xyxy (M,4)`、`scores (M,)`、`track_ids (M,) int64`（camera-local）、`origin (M,) uint8`（0=当該フレームのdecoder出力、1=根拠なしの保持・予測、2=不明）、`raw_index (M,) int64`（-1=対応なし）
- `StepOutput(source_frame, last_consumed_frame, raw, tracks)`
- `SequentialDetector`: `model_id`・`backend`・`lookahead_frames`、`reset(series)`、`step(frame_bgr, source_frame) -> list[StepOutput]`、`flush()`、`describe() -> dict`

## 実装すること（このターン）

1. `src/tennis_scene/evaluation/player_pose/temporal_detection.py`（新規。既存の `scoring.py`・`bundle.py` は変更しない）: 既存 matcher の一対一割当を再利用し、採点点列での欠測run・検出復帰、状態回復からの遅延、交差・独立box維持、重複/統合候補、位置・サイズの時間残差、追跡ID（ID switch・断片化・ID一貫性、対応を確認できた点・遷移だけを分母にする）を計算する。動き・交差の層の定義に必要な Meiji 固有の閾値は run 側の定数として渡す。README（同ディレクトリ）に定義と分母を追記する（既存の節は書き換えず、節を追加する）。
2. クラスタbootstrap による差の判定（上の4）。置き場所は再利用性で判断してよい（src なら同じ evaluation 配下、Meiji 固有なら run 側）。
3. `knowledge/runs/run-meiji-temporal-detr-detection/`: 連続媒体計画（24系列・13,656入力、媒体と両manifestの SHA-256 照合、表示順デコード、stride 1/2 の入力列）、track sidecar と系列 receipt の永続化形式（上の契約の情報を失わない。`FrameKey` と行番号で予測ファイルに結ぶ）、予測は既存 `prediction_rows.py` の `player_model_predictions_v1` を読み取りで再利用、速度manifest（上の5）と速度runner（既存の単フレームadapter: DINO `speed_models.Dino`、RF-DETR `rfdetr.benchmark_adapter()`、ECDet `edgecrafter.make_benchmark_adapter()`、RT-DETRv4 `benchmark_adapter()` を連続区間で計測。#2497 の同期境界・NVML・torch peak を再利用）、`README.md`（目的、条件、事前固定した判定規則と閾値、再現手順の骨組み）。
4. 単フレーム対照8条件の保存予測（`comparison-evidence.json` で SHA-256 を照合）に、1・2 の指標と層別を CPU で適用し、結果 JSON を作業出力に残す。これが時系列モデルとの比較の対照になる。
5. CPU テスト: 前回提案の4組（①reset と遅延出力の対象キー ②1箱を2人に割り当てる誤り・層別前後のマッチ差 ③未知点・打切り・不等間隔、高速移動に追従したとき残差ゼロ ④速度の順序・300件・warm-up除外・終端同期を疑似時計で）に加え、bootstrap 判定の手計算 fixture（優位・劣後・同等・保留の4ケース）。
6. pre-commit とテストを通して `codex/parent-2707-issue-2707-primary` に commit・push する。PR はまだ作らない（実験結果を入れて最後に作る）。

## GPU（単フレーム対照の連続区間での速度再計測）

上記が通ったら、単フレーム対照8条件の連続区間速度計測（前回見積もり約6分＋長系列で約12分）を共有 training queue に `--resource all` で投入してよい。これは本番計測なので、投入の直前に `training_queue.sh status`・`list` で**実行中・待機中のjobが無いこと**と、`nvidia-smi` で他のGPUプロセスが無いことを確認する。どちらかがあれば投入せず、その旨を報告して `state: "done"` で返す（親が空きを待って投入する）。投入した場合は job ID を `wait.kind: "queue"` で宣言して終了し、結果を受け取ったターンで集計する。queue worker の `start`・`serve` は禁止。`--provider codex --issue 2707` を付ける。enqueue はこの worktree を cwd にして行い、データ・出力のパスは絶対パスにする。

## 返すもの

commit SHA（完全）、ファイル一覧、テスト結果（件数・所要）、単フレーム対照の時間診断の要約（条件別の主要値）、速度計測を投入したか（job ID）またはしなかった理由、assets 統合後の runner 実装に必要なこと、未解決点。最終行は `PARENT_RESULT`（投入したなら queue 待機、しなければ done）。
