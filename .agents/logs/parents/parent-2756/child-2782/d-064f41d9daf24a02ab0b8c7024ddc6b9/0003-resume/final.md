指定の回帰スイートでは2,492件が通過しました。残る注釈 E2E では、supervisor が worktree の `.venv/bin/python` を直接起動し、`os.pidfd_open` を持たない Python 3.11.15 を使っていました。

worktree の `.venv` リンクを一時的に Python 3.11.17 環境へ向け、注釈2件を再実行しています。テスト終了時にリンクは元へ戻ります。同じステージ済みの変更で、結果確認後に commit・push・PR 作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T010453Z_ca9e86e1e892_phase1-annotation-e2e"]}}