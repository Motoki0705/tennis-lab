---
title: Codexの429再接続エラーが1件あると、完了したターンもruntime_errorになり待機宣言が渡らない
summary: Codexワーカーのeventsに429の再接続エラーが1件でも残ると、最終報告まで完了したターンもruntime_errorになり、宣言した待機の結果が渡らない。final.mdとjob状態を照合して手動で再開する。
applies_to: all
source: '2026-12-01 #3098 の major 修正ターン（親セッションの観察）'
created: &id001 2026-12-02
last_verified: *id001
evidence: runの events.jsonl に再接続429と turn.completed が両方あり、result.json の turn_end_reason が runtime_error になるかを確認する。
citations:
- path: .agents/ops/lib/agent_runtime_impl.py
  symbol: else "runtime_error"
- path: .agents/ops/lib/agent_events.py
  symbol: def runtime_errors_failed
---

2026-12-01、Codexワーカーが修正をcommitし、最終報告で `PARENT_RESULT` の `kind: "local"` 待機（push前の規約テスト）を宣言して `turn.completed` まで到達した。その直後に `Reconnecting... 2/5 (exceeded retry limit, last status: 429 Too Many Requests)` の error イベントが1件記録され、runは `result: failed`・`turn_end_reason: runtime_error`、follow-upは `runtime_failed` になった。宣言したローカルjobは exit 0 で終わったが、結果はワーカーへ自動で渡らず、pushも行われなかった。

ワーカーの結果が `runtime_failed` なら、返された最終報告とローカルjob・queueの実結果を照合する。待っていた処理が成功していれば、その確認結果を同じワーカーへの続行指示で渡す。
