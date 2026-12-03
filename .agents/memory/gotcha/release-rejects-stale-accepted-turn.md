---
title: 検証の記録後にworkerを再開すると、releaseが子の検証不足で拒否される
summary: record-result の後に同じ子のworkerを再開すると、release --ended が子の検証不足で拒否される。最新turnの結果で record-result をやり直す。
applies_to: all
source: '#2891 の release（2026-12-01）。#3047 は最初のturnで結果を記録した後、正式レビューの修正で2回目のturnを実行していた。'
created: &id001 2026-12-01
last_verified: *id001
evidence: 親の状態ファイルで、子taskの preflight.accepted_turn_id と worker_preflight.result_turn(task) の turn_id を比べる。違えば、release の verify_completion が当該の子で拒否する。
citations:
- path: .agents/ops/parent/development.py
  symbol: def verify_completion
- path: .agents/ops/parent/session.py
  symbol: accepted_turn_id
---

`release --ended` は、委任した子ごとに、受け入れ済みのturn（`preflight.accepted_turn_id`）が、取り消されていない最新のworker turnと一致することを要求する。

`record-result` は記録した時点の最新turnを受け入れ済みにする。そのため、記録した後に `run-worker --resume` や merge-continue の修正指示で同じ子のworkerを動かすと、ずれが残る。子がmerge済みで閉じていても、release は `#N: close, acceptance evidence or current result verification missing` で止まる。メッセージからは、どの条件で落ちたかが分からない。

対処:
- 最新turnの結果（`final.md`）、merge済みHEAD、CIを確かめる。
- `record-result --child N --evidence-file` で記録し直す。前の記録との違いも根拠に書く。

releaseの前に、全部の子で `accepted_turn_id` と最新turnを照合しておくと、1回で通る。
