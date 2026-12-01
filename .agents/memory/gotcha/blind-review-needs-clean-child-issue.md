---
title: 評価先を見せてはいけない目視判定は、結果を含まない別の子Issueで委任する
summary: run-workerは担当子Issueの本文（review-requestの証拠が入る「成果物・関連PR」を含む）を指示に同梱し、main公開済みのworkerログにも結果が残るため、独立判定は結果を書いていない新しい子Issueで委任し、実行記録で読んだファイルを監査する。
applies_to: all
source: '2026-12-02 #2882 の #3114 補助担当（visual）が、同梱された #3114 本文の自動連結結果を読んで判定を中止した。新しい子 #3157 で委任し直した。'
created: &id001 2026-12-02
last_verified: *id001
evidence: review-request 後の子Issue本文に「成果物・関連PR」節と証拠が入っていること、run_dir の prompt.md に「担当issueの原文」として本文全体が入ることを確かめる。main の .agents/logs/parents/ に子のworkerログ（final.md）が公開されることを git log で確かめる。
citations:
- path: .agents/skills/parent-session/references/review.md
  symbol: 依頼と同時に成果を記録する
- path: .agents/ops/parent/worker_prompt.md
  note: 共通のworker指示。担当issueの原文が同梱される
---

評価対象（自動連結・モデル出力など）を見ずに作るべきGT・目視判定を、結果が出た後の子Issueの補助担当（`--worker`）に任せると、独立性が崩れる。

- `review-request` の `--evidence-file` は、依頼と同時に子Issue本文の「成果物・関連PR」に記録される。
- `run-worker` は担当子Issueの本文全体を「担当issueの原文」として指示に同梱するので、指示で「コメントを読まない」と書いても本文経由で結果が届く。
- 子のworkerログは `.agents/logs/parents/parent-N/child-M/` として main に公開されるので、mainから作ったworktreeにも結果が入る。

対処:
1. 判定に要る入力だけを隔離したbundle（画像・候補・問い）にまとめ、作業領域から評価対象の出力を消し、bundleのSHA-256を固定する。
2. 結果を一切書いていない本文で新しい子Issueを作り、新しいセッションに委任する。指示で、他のIssue・PR・`.agents/logs/`・他のworktree・bundle以外の出力を開かないよう明記する。
3. 終了後、run_dir の events.jsonl で実行したコマンドと開いたファイルを監査し、判定記録のSHA-256を固定してから評価・照合を行う。
4. 誤って結果を見たworkerは判定を書かずに `needs_parent` で返すよう指示しておく（実際にこれで汚染を検出できた）。
