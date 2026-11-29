---
title: 記録専用PRの比較を更新するときは、開き直しでなくmainを取り込む
summary: 記録専用PRはbaseがmainの祖先ならmainが進んでもそのままマージできる。コンフリクトや照合の失敗で比較を更新するときは、開き直しでなくmainを取り込み、新HEADで実行証拠を結び直す。
applies_to: all
source: '2026-11-26 #1722 の記録PR #2570・#2574・#2597 のマージ（親セッションの観察）'
created: 2026-11-26
last_verified: 2026-11-29
evidence: mainの前進後に記録専用PRを close/reopen し、Knowledge library runのcheckoutが取得した merge SHA と pulls APIの merge_commit_sha を比べる。
citations:
- path: .agents/ops/lib/knowledge_ci.py
  symbol: def classify_pr
- path: .agents/ops/review/knowledge_records.py
  symbol: def observe_ci
- path: .agents/ops/review/knowledge_evidence.py
  symbol: _UNVERIFIED
---

- mainが進んでも、検証済みbaseと現在のPR比較のbaseがmainの祖先でコンフリクトが無ければ、既存の成功結果でマージできる。mainの取り込みは要らない。
- pulls APIの `base.sha` が古いまま、test mergeだけが新しいmainで作り直されることがある。このときKnowledge CIは「PR test merge parents do not match the pinned base and HEAD」で `records_only=false` になり、成果物を出さない。`PATCH pulls/N base=main` で `base.sha` を更新できる。
- close/reopen で再実行すると、イベントが持つmerge SHAで検査した後にGitHubがtest mergeを作り直す。その結果「knowledge records result merge_sha does not match」で止まる。
- 比較を更新する必要があるとき（コンフリクトや上の照合の失敗）に確実なのは、PRのbranchにmainを取り込み（競合する `.sequence` は大きい番号に解消）、新HEADで再現を実行し直すこと。PR本文の実行証拠の `head_sha`・`command`・`result` と、親の確認JSONを新HEADに合わせて `merge-continue --prs N` で渡す。
- 同じ `.sequence` や `knowledge/summary.md` を触る記録PRは、1本マージするたびに残りがコンフリクトになり、main取り込みが要る。
- 実行証拠の文章に「未検証」「未確認」などの語があると、「欠落・未検証0」のように否定の文脈でも拒否される。「検証できない参照0」のように言い換える。
