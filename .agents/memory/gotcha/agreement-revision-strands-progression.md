---
title: 合意改訂後は既存の進行が止まり、同じPR集合では古い確認runが返ることがある
summary: 合意改訂でレビュー進行の権限が古くなる。同じPR集合のmerge-confirmが古い確認runを返したら、未確認の別の関連マージ済みPRも指定すると新しいrunを作れる。
applies_to: all
source: '2026-11-26 #1722の合意改訂3とPR #2571のマージ後確認。2026-11-29 #2741のPR #2835・#2876のマージ後確認。'
created: 2026-11-26
last_verified: 2026-11-30
evidence: '#1722では合意改訂後に#2571の確認を続行できなかった。#2741では#2835単体で旧runが返り、#2835と#2876を指定すると新runで両方を確認できた。snapshotのregister、parked_claims、continue_progressionで分岐を照合。'
citations:
- path: .agents/ops/review/merge_gate_impl.py
  symbol: progression execution authority changed
- path: .agents/ops/review/post_merge.py
  symbol: def register
- path: .agents/ops/review/post_merge.py
  symbol: def parked_claims
- path: tests/e2e/agents_ops/test_progression_regressions.py
  symbol: def test_merge_confirm_takes_over_a_manual_merge_from_a_paused_progression
---

進行runは開始時の `authorization` に実行根拠のSHA-256を保存する。`agree` で目的や範囲を改訂して値が変わると、`merge-continue` は `progression execution authority changed` で止まる。改訂前に進行状況を `merge-status` で確認する。

マージ済みの対象は `merge-confirm --prs` で確認runへ移せる。古い進行が稼働中か親待ち以外のときは引継ぎが拒否される。`merge-confirm` はPR集合とmerge commitが同じ確認runを古い権限のまま再利用するため、同じ集合で呼び直しても続行拒否が残る。

2026-11-29の#2741では、未確認で同じ親の子Issueを閉じた別のマージ済みPRを加え、新しい集合で現在の権限を持つ確認runを作れた。旧runの対象は `transferred` になり、全対象が `completed` または `transferred` なら旧runの状態も `completed` になる。
