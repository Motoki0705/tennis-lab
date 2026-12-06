---
title: PR CI・main push CIを使わず、レビューと修正の完了後にそのままマージする
summary: PR CI・main push CIは使用しない。通常PRはレビューと修正後にそのままマージし、記録専用PRはローカル検証と親受入でマージする。
applies_to: all
source: 2026-12-06のユーザー指示（parent-session・GitHub Actions・ops-reportのCI全面解除）
created: 2026-11-29
last_verified: 2026-12-06
evidence: 2026-12-06の人間の指示と、正式レビュー・記録専用マージ・GitHub Actionsの現行仕様を照合する。
citations:
- path: .agents/skills/parent-session/references/review.md
  symbol: '#通知を受けたら'
- path: .agents/skills/parent-session/references/review.md
  symbol: '#記録専用prをマージする'
- path: .agents/ops/review/README.md
  symbol: '#マージ前検証とmainの前進'
---

2026-11-29にPR CI後のmain前進を待たない方針とした後、2026-12-06に人間はCIを全面解除する判断を出した。通常PRは正式レビューと修正の完了後にCIを待たずそのままマージし、記録専用PRもローカル検証（`kg_validate.py` / `kg_repro_paths.py`）と親の受入確認でマージする。GitHub ActionsのCI自動トリガーとops-report専用memory PRのCI必須条件も解除した。

正式レビューと記録専用PRの条件は [レビューとマージ](../../skills/parent-session/references/review.md) を参照する。CIゲートを再導入する変更を検討するときは、この判断と照合する。
