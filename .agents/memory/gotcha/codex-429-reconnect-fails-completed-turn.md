---
title: Codexの429再接続エラーが1件あると、完了したターンもruntime_errorになり待機宣言が渡らない
summary: Codexワーカーのeventsに429の再接続エラーが1件でも残ると、最終報告まで完了したターンもruntime_errorになり、宣言した待機の結果が渡らない。final.mdとjob状態を照合して手動で再開する。
applies_to: all
source: '2026-12-01 #3098 の major 修正ターン（親セッションの観察）'
created: &id001 2026-12-02
last_verified: *id001
evidence: run_dir の events.jsonl に type=error の Reconnecting ... 429 行と turn.completed が両方あり、result.json が turn_end_reason=runtime_error、inspect-worker の followup が runtime_failed になっているかを見る。agent_runtime_impl.py は events.failed のとき、quota・usage limit・rate limit の文字列を含まない誤りを runtime_error に分類する。
citations:
- path: .agents/ops/lib/agent_runtime_impl.py
  symbol: else "runtime_error"
- path: .agents/ops/lib/agent_events.py
  symbol: def runtime_errors_failed
---

2026-12-01、Codexワーカーが修正をcommitし、最終報告で `PARENT_RESULT` の `kind: "local"` 待機（push前の規約テスト）を宣言して `turn.completed` まで到達した。その直後に `Reconnecting... 2/5 (exceeded retry limit, last status: 429 Too Many Requests)` の error イベントが1件記録され、runは `result: failed`・`turn_end_reason: runtime_error`、follow-upは `runtime_failed` になった。宣言したローカルjobは exit 0 で終わったが、結果はワーカーへ自動で渡らず、pushも行われなかった。

手動親は `inspect-worker` の `followup.state` が `runtime_failed` なら、`final.md` の内容と `tl parent-local-jobs status <job_id>`（またはqueue・CIの結果）を照合する。待機対象が成功していれば、照合した結果を書いた続行指示で `run-worker --resume` を使い、追加の実装変更をしないよう指示する。`wait-worker` はこの状態で `wait_timeout` を返す場合があるので、待機の戻り値だけで判断しない。
