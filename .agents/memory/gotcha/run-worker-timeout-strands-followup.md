---
title: run-worker を timeout で包むと、ワーカーが止まり、follow-up が running のまま残る
summary: run-workerはワーカーのターン終了まで戻らない。timeoutで切るとワーカーがSIGTERMで止まり、再開が follow-up is active で拒否される。手動親はstop-workerで閉じてから再開する。
applies_to: all
source: '2026-11-30 #2748 の C6 #2961 の再開（親セッションの観察）'
created: &id001 2026-11-30
last_verified: *id001
evidence: worker_followup.check_admission は、同じ所有者の follow-up が ACTIVE なら生存を確かめずに再開を拒否する。development.py は手動親の stop-worker を inspect_manual(stop=True) に回し、終了を確認できたら worker_followup.stop で needs_parent にする。
citations:
- path: .agents/ops/parent/worker_followup.py
  symbol: worker follow-up is active; use wait-worker or stop-worker
- path: .agents/ops/parent/manual_workers.py
  symbol: def inspect_manual
- path: .agents/ops/parent/development.py
  symbol: return inspect_manual(session, args.child, stop=args.command == "stop-worker")
---

手動親の `run-worker` は、ワーカーのターンが終わるまで前面で動き、follow-up のcontrollerを兼ねる。2026-11-30に `timeout 300` で包んだところ、ワーカーは約3分でSIGTERM（exit 143）を受けて止まった。follow-up の記録は `running` のまま残り、次の `run-worker --resume` は `worker follow-up is active; use wait-worker or stop-worker` で拒否された。`wait-worker` は `followup_controller_unconfirmed` を返す。

`run-worker` は非同期のタスクとして起動し、時間で切らない。切ってしまった場合、手動親は `stop-worker --child N --spec stop.json` を使う。runnerの終了を確認したうえで、follow-up を `needs_parent` に閉じる。手動親では spec の内容はこの処理に使われず、Issue やワーカーが起動したローカルジョブは止まらない。その後、中断を伝える指示で同じ委任を再開する。ワーカーが中断前に起動したジョブは動き続けるので、二重に起動しないよう指示に書く。
