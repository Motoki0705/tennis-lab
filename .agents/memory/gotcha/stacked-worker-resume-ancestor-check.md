---
title: 積み上げた子のワーカーは、依存先PRのheadが動くと再開を拒否される
summary: 依存先がopenの子は、依存先PRのheadがbranchの祖先であることを再開時に検査する。依存先の修正後は、親がそのheadを子のbranchへmergeしてから再開する。
applies_to: all
source: '2026-11-30 #2748 の C6 #2961（C3 PR #2970 に積み上げ）と C5 #2939（C4 PR #2977 に積み上げ）の再開（親セッションの観察）'
created: &id001 2026-11-30
last_verified: *id001
evidence: launch.pyは依存先Issueがcontinueのときだけstacked_onに依存先PRのhead SHAを入れる。manual_workers.pyとsession.pyは、それぞれのhead_shaについて git merge-base --is-ancestor を実行する。
citations:
- path: .agents/ops/parent/launch.py
  symbol: '"stacked_on": stacked'
- path: .agents/ops/parent/manual_workers.py
  symbol: 'for base in planned["stacked_on"]:'
---

依存先の子Issueがまだ開いていると、親CLIはその依存先の唯一のPRのhead SHAを積み上げの基準として記録する。子のワーカーの再開（手動・自動とも）では、そのheadが子のbranchの祖先かを `git merge-base --is-ancestor` で検査する。依存先のPRが正式レビューの修正などでheadを進めると、子の自動再開は `git merge-base failed` で断られる。

対処として、親が依存先の新しいheadを子のbranchへmergeしてpushし、取り込みの内容を指示に書いて手動で再開する。依存先がマージされてIssueが閉じれば、この検査は行われない。依存先のレビュー中に子を長く動かす計画では、依存先のheadが動くたびにこの取り込みが要ると見込んでおく。
