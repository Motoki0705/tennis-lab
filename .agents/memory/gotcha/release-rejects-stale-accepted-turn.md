---
title: 検証の記録後にworkerを再開すると、releaseが子の検証不足で拒否される
summary: 正式レビューで保存した検証の後に通常のworker turnを続行すると、最終受入で証拠が古いと判定される。雛形のfacts.blockedを読み、最新turnを照合する。
applies_to: all
source: '#2891 の release（2026-12-01）。#3047 は最初のturnで結果を記録した後、正式レビューの修正で2回目のturnを実行していた。'
created: 2026-12-01
last_verified: 2026-12-07
evidence: verify_completion で preflight.accepted_turn_id と worker_preflight.result_turn(task) の turn_id を比較する。修正turn以外の不一致は全体受入の停止条件。acceptance-template の facts.blocked で理由を読む。
citations:
- path: .agents/ops/parent/development.py
  symbol: def verify_completion
- path: .agents/ops/parent/session.py
  symbol: accepted_turn_id
- path: .agents/ops/parent/completion.py
  symbol: def acceptance_template
---

正式レビューが検証を登録した後で、同じ委任の通常turnを続行すると、`preflight.accepted_turn_id` と現在のturnがずれることがある。解消するまで全体受入は停止し、`acceptance-template` の `facts.blocked` に対象の子と `close, acceptance evidence or current result verification missing` が出る。

Issueの終了、最新turnの最終報告、マージ済みHEADとローカル検証を確認する。自動記録を回復する必要がある場合は、現HEADの根拠を `verify-result --child N --evidence-file FILE` に渡す。正式レビューの修正turnは保存された対応とマージ後確認で照合される。
