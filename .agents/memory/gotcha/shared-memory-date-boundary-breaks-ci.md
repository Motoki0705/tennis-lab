---
title: 共有メモリの検証日がCIの基準日より進んでいると索引照合も失敗する
summary: 共有メモリのJST検証日がUTCのCIでは翌日だと、そのentryが未来日扱いで除外され、SUMMARYと層の索引も不一致になる。
applies_to: all
source: '2026-11-30の共有メモリPR #2936とPR #2940のCI調査。'
created: 2026-11-30
last_verified: 2026-11-30
evidence: 2026-11-30のsnapshotの4層を2026-11-29でauditすると未来日のentryとSUMMARY・workflow索引のエラーが出た。2026-11-30を指定すると0件だった。
citations:
- path: .agents/ops/shared_memory/schema.py
  symbol: need created <= last_verified <= today
- path: .agents/ops/shared_memory/validate.py
  symbol: today or date.today()
- path: .agents/logs/parents/parent-2903/child-2928/d-5a368c29a8b545dd983ca01430c529e3/0003-resume/final.md
  symbol: 未来日として拒否
  note: CIでの再現報告
---

2026-11-30のJST朝、メモリPR #2936で保存した `last_verified` がUTCでは翌日だったため、PR #2940のマージ結果を検査したCIがentryを未来日として拒否した。生成文書はそのentryを含むため、SUMMARYと層の索引も不一致と判定された。

未来日と索引エラーが同時に出たら、CIの基準日とentryの検証日を先に照合する。基準日を切り替えてauditすれば、日付境界による不一致かを切り分けられる。
