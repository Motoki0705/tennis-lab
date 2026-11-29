C2 Launcher との結合修正を `codex/parent-2903-issue-2929-primary` に push し、検証結果を [PR #2941](https://github.com/Motoki0705/tennis-lab/pull/2941) に更新しました。新しい HEAD は `d80ef9be7455e1da3b6684fe0d2a01cd41fb0d60` です。

1. **入口の解決**　運用レポートとレビュー評価を実ファイルから import できる位置に移し、`__path__` の書換えを削除しました。`merge-gate` は移行期間の checkout でも使う `review.merge_gate` を指します。C2 の release 版 `tl` で、修正前の5入口が `entry_missing` になることと、修正後の archive で全48入口の `--help` が通ることを確認しました。回帰試験は `test_all_entry_sources_are_resolvable_by_launcher` と `test_launcher_source_follows_package_precedence` です。
2. **世代 FD の継承**　直接の子には既存の FD と合わせて世代 FD を渡し、systemd 経由の起動と AI worker の環境からは FD 変数を除去します。FD がない世代では、子 Launcher が明示された同じ世代の共有 flock を取得します。実 Launcher で継承と再取得の両方を確認しました。回帰試験は `test_generation_child_passes_guard_and_another_fd`、`test_child_command_rejects_invalid_generation_fd`、`test_detached_runtime_launches_remove_generation_fd`、`test_generation_agent_runs_checkout_tools_in_worker_worktree` です。

関連294件と pre-commit は通過しました。依存を揃えた一時環境で `verify` は9.011秒で終了0、共有 `.venv` では Pillow を含む10件の差を検出して終了4でした。全 pytest と実ホストへの導入は未実施です。[PR CI は実行中です](https://github.com/Motoki0705/tennis-lab/actions/runs/46287684803)。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}