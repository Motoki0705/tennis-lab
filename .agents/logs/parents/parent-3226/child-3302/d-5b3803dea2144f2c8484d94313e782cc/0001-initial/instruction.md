# 担当: 親 #3226 のT1（三角測量の解析ヤコビアン、#3302）

`src/utils/geometry/triangulation.py` の `triangulate_points` で、有限差分のヤコビアンを解析式に置き換える。

- C1の試作（`knowledge/runs/run-i3228-scene-timing/probe.py`）を出発点にしてよい。
- 同値基準は人間が決めた。有効mask・inlier・棄却理由・選手IDが完全に一致し、座標の最大差が1 µm以内。
- 下流の配置・sceneで、座標に1 µmを超える差が出たら、取り込まずに返す。
- 固定7本の全フレームを、保存済みの入力からCPUで再生して比べる（C1の `measure-nodes.sh` と同じ入力）。この確認にGPUは使わない。
- `triangulate_points` のほかの呼出し元（ボールの再構成、BLCSの評価、ball3dの評価など）も、同じ基準で確かめる。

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
