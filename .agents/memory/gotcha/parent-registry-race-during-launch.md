---
title: 同じ親の待機・進行が動いている間の親CLIは、台帳の同時更新で終了値2になることがある
summary: レビュー進行が台帳の競合で終了値2になった事例。適用された範囲を確かめてから同じ入力で復帰した。
applies_to: all
source: '2026-12-03 の #3259。レビュー進行のcontrollerとワーカーの監視が動く状態で発生した。'
created: &id001 2026-12-03
last_verified: *id001
evidence: 親CLIがGitHub取得時の台帳変更を検出する回帰テストを参照する。
citations:
- path: .agents/ops/native/tl-registry/src/main.rs
  symbol: parent registry changed during GitHub retrieval
- path: tests/e2e/agents_ops/test_parent_lock_scope.py
  symbol: registry changed during GitHub retrieval
---

GitHubから取得している間に同じ親の台帳が更新されると、親CLIは取得前の状態を使った書き込みを止める。#3259 ではレビュー進行で3回（うち2回は連続）、当時のワーカー起動で2回発生し、同じ操作で復帰した。

CLIの応答や次の操作を先に確認する。レビュー進行で終了値2と警告が返り、進行が適用されていないと確かめた場合は、同じ入力で再実行できた。
