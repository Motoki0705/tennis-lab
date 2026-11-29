---
title: 手動親のmain checkoutはorigin/mainから大きく遅れることがあり、parent CLIは警告しない
summary: parent CLIの拒否が既知の修正済みバグに見えたら、まずcheckoutとorigin/mainの差（.agents/ops）とgit-syncの見送り理由を確かめる。
applies_to: all
source: '#2741 の PR #2876 merge-knowledge（2026-11-29）'
created: &id001 2026-11-29
last_verified: *id001
evidence: '2026-11-29、#2741。main checkout が origin/main より152 commit遅れていた。git-sync は checkout_jobs_running で19回以上見送られていた。その古いCLIで merge-knowledge を実行すると target_stopped: #2741 で止まったが、この照合は #2878 で修正済みだった。checkout が 35dc3cc に更新された後は、同じ操作系（merge-confirm）が通った。'
citations:
- path: .agents/ops/git_sync/cli.py
  symbol: checkout_jobs_running
---

parent CLI はrepoのmain checkoutから動く。そのcheckoutは git-sync が更新するが、ほかの親のCLIがcheckoutのjobを持っていると `checkout_jobs_running` で見送りが続き、origin/main から大きく遅れることがある。CLIは起動時にこの遅れを示さない。

確認方法: `git -C <main checkout> rev-list --count HEAD..origin/main -- .agents/ops` で、運用コードの差を確かめる。git-sync の最新の状態ファイルで、見送りの理由と回数も確かめる。拒否の原因が origin/main で修正済みなら、運用コードの不具合と判断する前に、checkout の更新を待つ。更新中のCLIは `checkout HEAD changed during wait` で止まるので、そのときは同じコマンドを再実行する。
