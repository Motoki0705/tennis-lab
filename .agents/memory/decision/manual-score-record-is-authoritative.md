---
title: 人間が確定した試合の得点記録は絶対的な正解として扱う
summary: 人間が確定した得点側・スコア記録（Clip Studio の projects.json など）は正解とし、映像からのAI判断と食い違ったらAI判断の誤りとして直す。
applies_to: all
source: '2026-11-29 #2753 の親担当の会話。終了原因GTのAI下書きで clip_008 の映像判断が手動記録の得点側と逆になった件について、人間本人が「手動記録が絶対に正しいです。clip 008についてはボレーがアウトで、そこが間違っています。」と回答した。'
created: &id001 2026-11-29
last_verified: *id001
evidence: 2026-11-29の人間の発言はsourceを参照。#2753の作業報告はclip_008の終了原因をout_longに訂正し、手動記録の勝者を採用した経過を記録する。
citations:
- path: src/tennis_scene/analytics/ingest/score_adapter.py
  symbol: def read_scores
- path: src/tennis_scene/analytics/README.md
  symbol: '#frozen-v4-audit-and-ingest'
- path: .agents/logs/parents/parent-2753/child-2753/d-24ce9cb876034f31a9ec49ac3ab129b6/0002-resume/final.md
  symbol: 勝者は手動記録どおり
  note: 判断の適用例
---

ユーザーは、人間が映像を見て確定した試合の得点記録（各ポイントの得点チーム、スコアの連鎖）を絶対的な正解とみなしている。

- AIの下書き・推定・注釈が手動記録の得点側と矛盾したら、手動記録を疑って変更を提案するのではなく、AI側の判断（着地のイン・アウト、接触の有無など）のどこが誤っているかを見直す。
- 手動記録の変更を人間に問い直す選択肢は出さない。矛盾した点は、手動記録と整合する解釈を探して直す対象として扱う。
- 終了原因や勝者推定の評価では、手動記録の得点側をGTの勝者とし、映像判断との矛盾はAI下書きの誤りの事例として誤り分析に残す。
- 手動確定値をAIが書き換えないという既存の規則と同じ方向の判断で、これをさらに強めたもの。
