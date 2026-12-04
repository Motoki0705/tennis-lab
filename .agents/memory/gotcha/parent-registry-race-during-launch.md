---
title: 同じ親の待機・進行が動いている間の親CLIは、台帳の同時更新で終了値2になることがある
summary: 親CLIが「registry changed during GitHub retrieval」で終了値2なら同じ操作を再実行する。run-worker起動中は台帳を書く別操作を避ける。
applies_to: all
source: '2026-12-03 の #3259（親ワークフロー改善）の作業。同じ親で wait-worker・merge controller・worker monitor が動いている間に5回発生した。'
created: &id001 2026-12-03
last_verified: *id001
evidence: 同じ親で wait-worker または merge-continue --wait を走らせたまま、別の親操作（merge-continue・improvement・run-worker）を実行し、終了値2と stderr のメッセージを確認する。run-worker の結果JSONでは launch_state=rejected_before_start、next_action=retry_same_operation になる。
citations:
- path: .agents/ops/native/tl-registry/src/main.rs
  symbol: parent registry changed during GitHub retrieval
- path: tests/e2e/agents_ops/test_parent_lock_scope.py
  symbol: registry changed during GitHub retrieval
- path: .agents/ops/parent/manual_workers.py
  symbol: retry_same_operation
---

親CLIは、GitHubから取得している間に同じ親の台帳が変わると、古い取得結果で書き込まないよう終了値2で止まる。待機（wait-worker）、マージ進行のcontroller、ワーカーのmonitorも同じ台帳を更新するので、親が並行して操作するとこれに当たりやすい。#3259 では merge-continue で3回（うち2回は連続）、run-worker の起動で2回発生し、どれも同じ操作の再実行で成功した。

- 終了値2でこのメッセージが出たら、指示ファイルや引数を変えずに同じ操作を再実行する。数秒から十数秒おいた数回の再試行で足りた。
- run-worker が `rejected_before_start` と `retry_same_operation` を返したときは、ワーカーは起動していない。同じ子に対して、`--from` や `--worker` を付けずに `run-worker --child N --prompt-file …` で起動し直す（委任の予約はすでにある）。続く wait-worker は「no recorded run for the current manual worker delegation」で終了値2になるので、起動し直してから待つ。
- run-worker の起動準備中（worktree作成から runner 起動まで）に、improvement・sync・create-child など台帳を書く操作を並行させると、起動側が拒否されやすい。起動を確認してから行う。
- 待機中の wait-worker も「delegation/latest run changed during wait」で終了値2になることがある。`--after-run` を外して待ち直す。
