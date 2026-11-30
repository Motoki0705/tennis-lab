---
title: コンフリクトが無ければ既存のPR CIでマージし、マージ後のmain CIは待たない
summary: PR CI成功後にmainが進んでも、コンフリクトが無ければmainを取り込まず既存の成功でマージする。コンフリクト時だけ修正後にCIをやり直し、マージ後のmain CIは待たない。
applies_to: all
source: 2026-11-29のユーザー指示（parent-sessionの自動マージにおけるCI待機の見直し）
created: &id001 2026-11-29
last_verified: *id001
evidence: 2026-11-29の人間の指示を記したsourceと、正式レビュー・記録専用マージの現行仕様を照合する。
citations:
- path: .agents/skills/parent-session/references/review.md
  symbol: '#通知を受けたら'
- path: .agents/skills/parent-session/references/review.md
  symbol: '#記録専用prをマージする'
- path: .agents/ops/review/README.md
  symbol: 意味的な衝突
---

2026-11-29、人間はマージ前後のCI待ち時間を短くすることを優先し、PR CIが成功した時点から `main` が進んだことで生じる意味的な衝突は、マージ後の `main` で見つかってよいと判断した。記録専用PRにも同じ待機方針を求めた。

正式レビューと記録専用PRの条件は [レビューとマージ](../../skills/parent-session/references/review.md) を参照する。待機を増やす変更を検討するときは、この判断と照合する。
