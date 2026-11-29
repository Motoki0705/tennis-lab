---
title: 合意の改訂は進行中のレビュー・マージ後確認を止める
summary: 親の合意をagreeで改訂すると、改訂前に始めたレビュー進行は権限変更で続行できない。止まったrunのPRはmerge-confirmで引き継げるが、改訂前にマージ後確認まで終える。
applies_to: all
source: '2026-11-26 #1722 で合意を改訂3に更新した後、#2571 のマージ後確認が続行できなかった（親セッションの観察）'
created: 2026-11-26
last_verified: 2026-11-29
evidence: post_merge_wait のrunがある状態で agree を保存し、merge-continue の応答と、そのrunが parent_wait で止まった後の merge-confirm --prs の応答を確かめる。
citations:
- path: .agents/ops/review/merge_gate_impl.py
  symbol: progression execution authority changed
- path: .agents/ops/review/post_merge.py
  symbol: def parked_claims
  note: 親待ちのrunからのPRの引継ぎ
---

- 進行runは開始時の `authorization`（実行根拠のSHA-256を含む）を保存し、続行時に現在の値との一致を求める。`agree` で目的・範囲を足しただけでも一致しなくなり、`merge-continue` は「progression execution authority changed」で止まる。
- 古いrunが `parent_wait` で止まっていれば、マージ済みのPRは `merge-confirm --prs` で新しい確認runへ引き継いで後確認できる。古いrunのcontrollerが稼働中、または親待ちでない場合は拒否される。
- それでも、合意を改訂する前に `merge-status` で全PRが `completed` になったことを確かめるのが確実。
- すでに止まった場合も、状態ファイルを手で書き換えない。PRのマージとIssueの状態を照合し、`merge-confirm --prs` で記録に残す。
