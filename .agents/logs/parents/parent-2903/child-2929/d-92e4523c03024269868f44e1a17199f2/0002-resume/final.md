正式レビューの7件を修正し、同じブランチ `codex/parent-2903-issue-2929-primary` に push しました。受入条件ごとの証拠と検証結果を ready の [PR #2941](https://github.com/Motoki0705/tennis-lab/pull/2941) に更新しました。

HEAD `d26eb9d68c8fcb7f01604393f94a822c31d06ac7`

1. **Git の操作先**　対象 repo を明示する Git 呼び出しで、呼出元のリポジトリを指す環境変数を共通処理で除去しました。`test_generation_cleanup_apply_auto_uses_only_target_repository`
2. **実行コードと worker の環境**　installer は世代のコードから実行し、worker には呼出元の `PYTHONPATH` を復元しました。指定 source の外からの runtime import も拒否します。`test_generation_ops_install_runs_code_root_installer`、`test_generation_agent_runs_checkout_tools_in_worker_worktree`、`test_launcher_rejects_runtime_imported_outside_selected_source`
3. **Launcher の必須変数**　root・repo・home を必須にし、世代 ID と source SHA の片方だけがある起動を拒否します。`test_incomplete_generation_refuses_to_guess`、`test_partial_launcher_environment_is_not_a_checkout`
4. **Pillow の依存照合**　Pillow を照合に含め、遅延 import を含む外部依存の網羅性を AST で検査します。`test_verifier_exit_contract[pillow-4-dependency_mismatch]`、`test_runtime_lock_covers_external_imports`
5. **運用 state**　候補検査と controller が読取専用の検査を共有し、不正なレビュー進行を終了3で報告します。dispatcher と親レジストリの検査も補いました。`test_verifier_and_merge_controller_share_progression_contract`、`test_state_probe_rejects_invalid_dispatcher_journal_fields`、`test_state_probe_rejects_registry_review_without_progression_id`
6. **repo root 推測の静的検査**　同じディレクトリのコード資産を参照する形を列挙し、可変添字や `joinpath("..")` などの親階層参照を拒否します。`test_source_guard_catches_repo_root_guesses`、`test_source_guard_allows_same_directory_assets`
7. **cleanup の既存試験**　fixture を package import に合わせ、削除直前の再照合と worktree HEAD 保護の検査を通しました。`test_approved_delete_rechecks_each_entry_right_before_deleting`、`test_worktree_head_is_compared_before_removal`

関連293件と、コミット時の ruff・mypy が通過しました。高負荷の並列実行では checkout の保持者表示が1件だけ空になりました。checkout・cleanup を単独で再実行し、表示を含め101件すべて通過しました。

新しい HEAD の archive では全48入口を確認し、依存を揃えた一時入力で `verify` は **9.793秒で終了0**。コミットの `uv.lock` と共有 `.venv` には Pillow を含む10件の差があり、終了4を確認しました。

契約 v1 に沿って、C2 は `generation.json`、`entries.json`、`runtime.verify --json` を利用できます。verify は親レジストリ、レビュー進行、dispatcher schedule、掲示板DB、AutoDream を読み取ります。移行中の checkout での寿命 lock 保持と、世代からの起動時にメイン checkout の寿命 lock を取得しない動作を確認しました。共有 `.venv` の同期、実ホスト state の検査、Rust Launcher との通し試験は C5 に引き継ぎます。全 pytest は未実施で、[PR CI は実行中](https://github.com/Motoki0705/tennis-lab/actions/runs/46285079043)です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}