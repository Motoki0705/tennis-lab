---
title: 記録専用PRの比較を更新するときは、開き直しでなくmainを取り込む
summary: 記録専用PRを開き直しても同じbaseのtest merge SHAがずれる場合がある。比較の修復が必要ならmainを取り込み、新HEADで実行証拠を更新する。
applies_to: all
source: '2026-11-26 #1722 の記録PR #2570・#2574・#2597 のマージ（親セッションの観察）'
created: 2026-11-26
last_verified: 2026-11-30
evidence: 2026-11-26の記録PRで観測したclose/reopen後のSHA不一致を、classify_prの親照合とrequire_current_comparisonの同一baseでの照合に照らす。証拠文の拒否条件はknowledge_evidence.pyを参照。
citations:
- path: .agents/ops/lib/knowledge_ci.py
  symbol: def classify_pr
- path: .agents/ops/review/knowledge_records.py
  symbol: def require_current_comparison
- path: .agents/ops/review/knowledge_evidence.py
  symbol: _UNVERIFIED
- path: .agents/skills/parent-session/references/review.md
  symbol: '#記録専用prをマージする'
- path: knowledge/docs/format.md
  symbol: '#id連番ファイル名'
---

2026-11-26の記録PRでは、pulls APIの `base.sha` とtest mergeの親がずれると、Knowledge CIは `PR test merge parents do not match the pinned base and HEAD` で記録専用と判定できなかった。close/reopen後にGitHubがtest mergeを再生成した例もある。現在は、検査成果物とPR比較のbaseが同じときにtest merge SHAが違うと照合に失敗する。baseが進んだ場合は両baseの祖先関係を確認する。

競合や照合失敗で比較を更新するときは、[記録専用PRの手順](../../skills/parent-session/references/review.md#記録専用prをマージする) に沿ってmainを取り込み、新HEADでPR本文の実行証拠と親の受入確認を結び直す。`.sequence` の競合時は [連番の規約](../../../knowledge/docs/format.md#id連番ファイル名) に従い、未マージ側の新規ノードを採番し直して最大値、リンク、summaryを整える。

実行証拠の `未検証` や `未確認` は「欠落・未検証0」のような文脈でも拒否される。2026-11-30の#2971でも、パス検査の「0 unverifiable」を「未確認0」と訳して拒否された（同じ落とし穴の2回目）。検査で実際に確認した件数や結果を記載し、「検証不能0」のように書く。
