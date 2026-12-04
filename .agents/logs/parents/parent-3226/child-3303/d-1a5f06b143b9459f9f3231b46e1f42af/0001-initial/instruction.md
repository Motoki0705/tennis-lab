# 担当: 親 #3226 のT2（人物の三角測量のnode内プロセス分割、#3303）

人物の三角測量のnode（`src/tennis_scene/pipeline/components/people/triangulation.py`）で、独立な点（フレーム・関節）の処理をプロセスに分け、最長クリップの三角測量の露出を縮める。受入条件と固定条件は #3303 の本文が正本。

## 先行の子でmainに入ったもの（前提）

- #3302（PR #3319）: `triangulate_points` の解析ヤコビアン。三角測量のCPU時間が約23%短縮。この後の `triangulate_points` を前提にする。
- #3301（PR #3325）: DINO・ViTPoseの先読みと非同期転送。
- #3321（PR #3346）: CLIP-ReIDの正規化をバッチ不変にした。
- #3300（PR #3385、merge commit `7bbb3a0fc`）: `PlanExecutor` が、CPU nodeとscene exportをspawnしたワーカープロセスで実行する（既定4ワーカー、1クリップにつきCPU処理1件、各ワーカーのOMP・MKL・OpenBLAS・Torchは2スレッド、作業量予約はCPU4件と親のGPU側で計15 GiB）。三角測量のnodeは、このワーカープロセスの中で実行される。実装の仕様は `src/tennis_scene/pipeline/README.md` と `runtime/cpu_workers.py`。

## #3300 のレビューで分かった注意点（同じ種類の問題を避ける）

- **キャッシュidentity**: componentのソースを変えると `code_sha256` と実行キーが変わり、既存のstoreの成果物と完成マーカーが失効する。出力を変えない変更は、#3325・#3385 と同じ仕組み（`src/tennis_scene/pipeline/provenance/*_cache_compatibility.json` と `source_identity.py`）で、完全なハッシュの照合により従来のidentityに対応づける。照合できないソースは新しいidentityのままにする（黙って古いidentityにしない）。固定mainで作ったstoreを新HEADから `overwrite=false` で再利用でき、該当nodeが `cached` になることを試験で確かめる。
- **中断・異常終了**: プロセスプールは、親の中断（KeyboardInterrupt）や例外で、実行中の子を終了させて回収する。`shutdown(wait=True)` で実行中の子を待ち続けない。二度目の中断でも後片付けを飛ばさない。実際の子プロセスの処理中に中断する試験で確かめる。
- **入れ子のプロセス**: 三角測量のnodeは、#3300 のCPUワーカー（spawnしたプロセス）の中で動く。その中でさらにプロセスを起動する。起動方式（spawn）、子でのCUDA初期化の禁止、スレッド数の環境変数、CPUワーカーの作業量予約との関係を決めて記録する。
- **計測**: `inference_recording` が有効なときに、子プロセスの計測が失われず、計測の量で成果物の採用が止まらないこと（#3300 で、計測イベントを上限付きで退避する仕組みが入った）。
- **比較の正規化**: `body_placement` の成果物は solver の計時値（`solver.work.wall_seconds`・`solver.attempts[].final_solve.wall_seconds`）を含み、実行ごとにartifact IDが変わる。比較では、この計時値だけを正規化して識別値を比べる。異なるHEAD間の比較では、`ball_events.provenance.code_commit`（生成したコードのGit HEAD）の差も許容してよい。正規化したフィールドは記録する。それ以外の差は正規化せずに報告する。

## 並列数の規則

- 合計のプロセス数（CPUワーカー数 × 三角測量の分割数）と、合計のスレッド数が、論理コア数を大きく超えない規則を決める。例: 分割数を実行時の設定にし、既定はCPUワーカー数と論理コア数から決める。同時に三角測量が走るクリップ数も考える。
- 共有マシンのメモリは他の親と共有で、逼迫することがある。分割したときのピークRSSを測り、作業量予約に反映する。
- C1では、8プロセスで1本42秒→13秒、出力配列が一致した（`knowledge/runs/run-i3228-scene-timing/`）。

## 同値性と計測

- 分割数1と分割したときで、固定7本の全フレームを保存済みの入力からCPUで再生し、三角測量の出力と下流（配置・scene）の成果物がバイト一致することを確かめる（C1の `measure-nodes.sh` と同じ入力）。この確認にGPUは使わない。
- 分割数ごと（1・2・4・8など）に、三角測量のwall・CPU時間・ピークRSSを記録する。最長クリップ（`clip_035`）の短縮を示す。CPUワーカー4と同時に動いたときの値も、模擬できる範囲で示す。

## 共通の進め方

- 担当子issueの本文が、受入条件と固定条件の正本。親 #3226 の「全体方針・合意事項」（2026-12-03の人間の判断）と、C1のレポート（`knowledge/runs/run-i3228-scene-timing/report.md`）を先に読む。
- 実装は `src` に入れ、試験を設計してから書く。旧経路は同じPRで削除する。静かなフォールバックを置かない。
- GPUを使う確認は、共有training queueに `--resource all`・`--issue <担当の番号>`・`--provider codex` で投入する。`TRAINING_QUEUE_DIR` はメインのrepo rootの `.training_queue/` にする。queue workerは稼働中なので、`start`・`serve` はしない。投入したjob IDを `waiting` の `queue` として宣言して終了する。
- CPUで長く走る処理は `tl parent-local-jobs start` で起動し、job IDを `waiting` の `local` として宣言する。マシンのメモリは他の親と共有で、逼迫することがある。CPU枠・メモリの見積もりを正しく付ける。
- 同じ親の下で、ほかに作業中のワーカーはない。#3304 の最終比較が、この子のマージ後に始まる。担当の範囲の外のファイルは変えない。共通のファイルを触る必要が出たら、変更を小さく保ち、PR本文に書く。
- ローカルの検証（関連試験、push前の規約試験、ruff・mypy）が通ったら、ready のPRを作る（`Closes #<担当の番号>`、本文は日本語）。PR本文には、同値性の証拠（比較した成果物と結果）、計測の表、queue・local jobのID、残る確認事項を書く。
- 想定外の事態（同値性が崩れる、合意の基準を満たせない、範囲の拡大が必要、GPUの使用が目安を超える）は、自分で範囲を広げずに、根拠を添えて `needs_parent` で返す。

## 最終報告

- 変更の要点と、同値性の結果
- 計測の表（変更前後）
- PR番号とHEAD
- 残る確認事項
