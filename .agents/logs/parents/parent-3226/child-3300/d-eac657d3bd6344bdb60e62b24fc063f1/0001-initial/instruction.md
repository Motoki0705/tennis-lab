# 担当: 親 #3226 のA1（クリップ間の並行、#3300）

`PlanExecutor` で、CPU nodeとクリップの書き出しをワーカープロセスで実行し、主プロセスは別クリップのready nodeを進める。成果物はワーカー数1と4でバイト一致させる。

- まず、`src/tennis_scene/pipeline/runtime/runner.py`（`PlanExecutor`）・`execution_plan.py`・`batching.py`・`inference_runtime.py`・`storage/clip_store.py`、`pipeline/orchestration/video_batch.py`、`multiview_scene/__main__.py` を読み、設計を決める。
  - 受け渡しと公開の方式、ready nodeの選択規則、メモリの上限、進捗の書込、`inference_recording` の扱い。
- 設計に大きな選択肢が残る場合（例: ワーカーが公開するか主プロセスが公開するかで、storeの契約を変える必要がある）は、実装の前に、選択肢と推奨を添えて `needs_parent` で返してよい。
- スレッドではなくプロセスを使う（C1で、スレッドの並列はGILで悪化した）。

## 共通の進め方

- 担当子issueの本文が、受入条件と固定条件の正本。親 #3226 の「全体方針・合意事項」（2026-12-03の人間の判断）と、C1のレポート（`knowledge/runs/run-i3228-scene-timing/report.md`）を先に読む。
- 実装は `src` に入れ、試験を設計してから書く。旧経路は同じPRで削除する。静かなフォールバックを置かない。
- GPUを使う確認は、共有training queueに `--resource all`・`--issue <担当の番号>`・`--provider codex` で投入する。`TRAINING_QUEUE_DIR` はメインのrepo rootの `.training_queue/` にする。queue workerは稼働中なので、`start`・`serve` はしない。投入したjob IDを `waiting` の `queue` として宣言して終了する。
- CPUで長く走る処理は `tl parent-local-jobs start` で起動し、job IDを `waiting` の `local` として宣言する。マシンのメモリは他の親と共有で、逼迫することがある。CPU枠・メモリの見積もりを正しく付ける。
- 同じ親の下で、別のワーカーが並行して作業している（クリップ間の並行 #3300、先読みと非同期転送 #3301、三角測量の解析ヤコビアン #3302）。担当の範囲の外のファイルは変えない。共通のファイルを触る必要が出たら、変更を小さく保ち、PR本文に書く。
- ローカルの検証（関連試験、push前の規約試験、ruff・mypy）が通ったら、ready のPRを作る（`Closes #<担当の番号>`、本文は日本語）。PR本文には、同値性の証拠（比較した成果物と結果）、計測の表、queue・local jobのID、残る確認事項を書く。
- 想定外の事態（同値性が崩れる、合意の基準を満たせない、範囲の拡大が必要、GPUの使用が目安を超える）は、自分で範囲を広げずに、根拠を添えて `needs_parent` で返す。

## 最終報告

- 変更の要点と、同値性の結果
- 計測の表（変更前後）
- PR番号とHEAD
- 残る確認事項
