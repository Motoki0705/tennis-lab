PR #3219のmajor 7件を修正しました。レビュー時のHEADで各指摘を再現し、修正後の対象テストは30件すべて成功しました。指摘2の引継ぎ前通知は #3204 で扱います。 [正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3219#issuecomment-7337670352)

隔離checkoutで `tests/e2e/agents_ops` 全体を含むCI相当のCPUテスト、lint・PostgreSQL、最終版テストによるCodexの修正前再現を起動しました。更新したTUIパッチのCLIビルドは成功し、TUI全体テストを実行中です。結果を受け取ったターンで、コミットとpush前の規約テストに進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T071851Z_8fe8633e9028_pr3219-major-codex-rust","20261202T072858Z_e0c9a4c2816a_pr3219-major-ci-cpu","20261202T072858Z_268d7c675499_pr3219-major-ci-support","20261202T072857Z_4f8d64ed90c6_pr3219-major-red-callback"]}}