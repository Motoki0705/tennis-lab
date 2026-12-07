---
title: 評価先を見せてはいけない目視判定は、結果を含まない別の子Issueで委任する
summary: 委任CLIは担当Issue本文を同梱し、公開済みworkerログはmainに残る。独立判定は結果を含まない新しい子Issueで委任する。
applies_to: all
source: '2026-12-02 #2882 の #3114 補助担当（visual）が、同梱された #3114 本文の自動連結結果を読んで判定を中止した。新しい子 #3157 で委任し直した。'
created: 2026-12-02
last_verified: 2026-12-07
evidence: 委任時の prompt.md に「担当issueの原文」として本文全体が入ることを worker_instruction.py で確かめる。main の .agents/logs/parents/ に公開済みの final.md が残ることを git log で確かめる。
citations:
- path: .agents/ops/parent/worker_instruction.py
  symbol: 担当issueの原文
- path: .agents/ops/worker_logs/README.md
  symbol: '#公開パスとschema-version-1'
---

評価対象（自動連結・モデル出力など）を伏せるGT・目視判定を、結果を公開した子Issueの補助担当（`--worker`）に任せると、独立性が崩れる。

- 委任CLIは担当子Issueの本文全体を「担当issueの原文」として指示に同梱する。本文に成果や検証結果があれば、コメントを開く前に目に入る。
- 子のworkerログは `.agents/logs/parents/parent-N/child-M/` としてmainに公開される。公開後にmainから作ったworktreeにも結果が入る。

対処

1. 判定に要る入力だけを隔離したbundle（画像・候補・問い）にまとめ、作業領域から評価対象の出力を除き、bundleのSHA-256を固定する。
2. 結果を含まない本文で新しい子Issueを作り、新しいセッションに委任する。参照をその子Issueとbundleに限る。
3. 終了後、events.jsonlで実行したコマンドと開いたファイルを監査し、判定記録のSHA-256を固定してから評価・照合を行う。
4. 評価対象の結果が見えた場合は、判定を中止し `needs_parent` で理由を返す。
