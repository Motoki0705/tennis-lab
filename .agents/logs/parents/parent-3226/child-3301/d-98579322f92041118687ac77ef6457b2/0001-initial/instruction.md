# 担当: 親 #3226 のA2（先読みと非同期転送、#3301）

DINOとViTPoseの入力の前処理を、上限付きで先読みする。ViTPoseのheatmapのD2Hを非同期にし、decodeを次のbatchのGPU計算と重ねる。モデルの出力と下流の成果物は、変更前後でバイト一致させる。

- まず、各モデルのbatch adapterと推論runtimeを読み、前処理・転送・decodeが今どこで同期しているかを確かめる。
  - `src/tennis_scene/pipeline/components/people/`（人物検出・pose・特徴）
  - `src/tennis_scene/pipeline/runtime/batching.py`・`inference_runtime.py`
- C1の実測では、DINOの前処理（wall 544秒）とViTPoseの前処理（200秒）・heatmap decode（65秒）が大きい。
- `clip_037` など短いクリップで、変更前後をGPUで比べる（共有queue、合計約1時間以内）。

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
