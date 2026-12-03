# 担当: PR #3352 の実装をこの子Issueの成果として出し直す

親 #3259 は分割前に、親自身への委任（primary）で PR #3352（branch `codex/parent-3259-issue-3259-primary`、HEAD `f529377f3b95fa668f152c5010f0b5fc25518076`）を作った。この子Issueの範囲の実装・テスト・文書がすべて入っており、GitHub CI（Python）は成功済み。分割後の正式レビューと修正を担当ワーカーに結び付けるため、この担当の branch から同じ内容のPRを作り直す。

あなたの worktree は f529377 から始まっている（`git log -1` で確認する）。

## やること
1. コードは原則として変えない。PR #3352 の本文の「受入条件の確認」にあるテストのうち、終端通知・上限の対象E2Eと単体テスト（`tests/e2e/agents_ops/test_worker_followup.py`、`tests/unit/agents_ops/test_worker_followup.py`、`tests/unit/agents_ops/test_worker_wait_sources.py`）を実行して通ることを確かめる。失敗したら原因を調べて直し、理由を報告する。
2. 共通指示どおり push 前の規約テスト（`scripts.ci_metrics.prepush`）を実行してから自分の branch を push する。
3. ready PR を作る。本文は日本語で、先頭に `Closes #<担当Issue>` と `Refs #3259`、`PR #3352 を置き換える（分割前に親自身への委任で作成したため）` と明記し、PR #3352 の本文の「変更」「受入条件の確認」「検証」「互換性と未確認事項」を、今回あなたが確かめた結果で更新して載せる。
4. PR #3352 は親が閉じるので、触らない。

最終報告: 新しいPR番号、完全なHEAD（f529377 と同じならその旨）、実行したテストと結果。
