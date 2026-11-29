---
title: 特定の実験だけを進めるためのscript・controllerは、常設のsrcに残さない
summary: 一度限りの実験進行用コードは常設のsrcから除き、再現に必要なscriptと実行時点の記録をknowledgeに残す。
applies_to: all
source: 2026-10-14 のユーザー指示（#1097 の整理、#1109）。同じ整理の指示が過去にも繰り返された
created: 2026-10-14
last_verified: 2026-11-29
evidence: 2026-10-14の指示（#1097、#1109）はsourceを参照。固定seed追加・10 run列挙・一括report生成用controllerを除いた例はBLCS READMEにあり、実行時のcommitとreproが残っている。
citations:
- path: .agents/skills/parent-session/references/workers.md
  symbol: '#ナレッジ記録prの作成'
- path: knowledge/docs/artifacts-and-maintenance.md
  symbol: '#run成果物の保存基準'
- path: src/tasks/blcs/ablation/README.md
  symbol: 専用controllerは常設コードから除去
---

人間は、固定runの列挙や再試行、一回限りの集計など、特定の実験を進めるためのコードが常設の `src/` に残っていないかをマージ前のレビューで確認するよう繰り返し求めた。再利用する学習・評価・ablation部品は既存のタスク構成に合わせて残す。個別PRの配置指定は、そのタスクの要件として扱う。

再現に必要なscriptと実行時点の記録の配置は [ナレッジ記録PRの作成](../../skills/parent-session/references/workers.md#ナレッジ記録prの作成) を参照する。
