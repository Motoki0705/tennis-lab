# 担当: 親 #3226 のR1（推論記録の資源採取によるGIL競合を取り除く、#3450）

担当子issue #3450 の本文が、受入条件と固定条件の正本。

主プロセスの推論記録には、資源を採取するスレッドがある（`src/utils/inference_recording.py` の `InferenceRecorder`、`src/utils/inference_resources.py` の `ResourceSampler`）。このスレッドが、同じプロセスの計算をGILの取り合いで遅くしている。採取の方式を変え、主プロセスの計算を遅くしないようにする。

- 根拠は #3303 の切り分け（issue #3303 のコメント7384476195）。
  - 再現の方法は、`.claude/worktrees/parent-3226-issue-3303-primary/outputs/i3303-triangulation/superlinear-v1/` の `rss-overhead.json` と、それを作ったスクリプトを読んで流用してよい。
  - そのworktreeには書き込まない。
- 親の簡易計測の再現コードは `[local path]`。読み取り専用で、置き場所は消えることがある。
  - 0.5秒間隔では、SciPyの `least_squares` の繰り返しが6.5秒から10.3秒に伸びた。
  - 1回の採取は、空いていれば4 ms、競合すると約0.6秒だった。
- 計測の対象のプロセスに、別の採取スレッドを置かない。時間とCPUは、外部のプロセスか `wait4`・`getrusage` で採る。
- 三角測量の子 #3303 は、別のworktreeで並行して作業している。三角測量のコードと、#3303 のPR #3438 が触るファイルは変えない。


## 共通の進め方

- 担当子issueの本文が、受入条件と固定条件の正本。親 #3226 の「全体方針・合意事項」（2026-12-03の人間の判断）と、C1のレポート（`knowledge/runs/run-i3228-scene-timing/report.md`）を先に読む。
- 実装は `src` に入れ、試験を設計してから書く。旧経路は同じPRで削除する。静かなフォールバックを置かない。
- GPUを使う確認は、共有training queueに `--resource all`・`--issue <担当の番号>`・`--provider codex` で投入する。`TRAINING_QUEUE_DIR` はメインのrepo rootの `.training_queue/` にする。queue workerは稼働中なので、`start`・`serve` はしない。投入したjob IDを `waiting` の `queue` として宣言して終了する。
- CPUで長く走る処理は `tl parent-local-jobs start` で起動し、job IDを `waiting` の `local` として宣言する。マシンのメモリは他の親と共有で、逼迫することがある。CPU枠・メモリの見積もりを正しく付ける。
- 同じ親の下で、別のワーカーが並行して作業している（三角測量のnode内分割 #3303）。担当の範囲の外のファイルは変えない。共通のファイルを触る必要が出たら、変更を小さく保ち、PR本文に書く。
- ローカルの検証（関連試験、push前の規約試験、ruff・mypy）が通ったら、ready のPRを作る（`Closes #<担当の番号>`、本文は日本語）。PR本文には、同値性の証拠（比較した成果物と結果）、計測の表、queue・local jobのID、残る確認事項を書く。
- 想定外の事態（同値性が崩れる、合意の基準を満たせない、範囲の拡大が必要、GPUの使用が目安を超える）は、自分で範囲を広げずに、根拠を添えて `needs_parent` で返す。

## 最終報告

- 変更の要点と、同値性の結果
- 計測の表（変更前後）
- PR番号とHEAD
- 残る確認事項

## 追加の注意

- この子はGPUを使わない。本番CLIでのGPU込みの効果は、#3304 で測る。
- `InferenceRecorder` は、シーンpipeline以外でも使われる（`meiji_v6`、`multiview_scene`、注釈の擬似ラベル、`inference_benchmark`）。それらの試験も通す。
