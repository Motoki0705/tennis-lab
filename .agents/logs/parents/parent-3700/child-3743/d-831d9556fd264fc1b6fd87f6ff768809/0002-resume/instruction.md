## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T121952Z_4106cafbc4b3_parent-guidance-regression",
      "name": "parent-guidance-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 458.046,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/e2e/agents_ops/test_parent_session.py::test_wait_supplement_watches_latest_exact_title_and_refreshes_labels[supplement:skipped]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_project_query_lock_boundary_and_stale_write_rejection[True]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_project_write_owner_conflict_preserves_applied_write_and_recovers[createProjectV2Field]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_project_write_owner_conflict_preserves_applied_write_and_recovers[createProjectView]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_changed_registry_rejects_stale_delegation[session]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_changed_registry_rejects_stale_delegation[generation]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_changed_registry_rejects_stale_delegation[status]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_changed_registry_rejects_stale_delegation[tasks]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_changed_registry_rejects_stale_delegation[reviews]\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_changed_registry_rejects_stale_delegation[extension]\nFAILED tests/e2e/agents_ops/test_progression_cli.py::test_private_review_text_is_not_published_or_rereviewed\n================== 17 failed, 407 passed in 455.36s (0:07:35) =================="
    },
    {
      "job_id": "20261207T121952Z_d1bb50552348_prepush",
      "name": "prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 95.09,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\n    self.error(msg % ' '.join(argv))\nself = ParentArgumentParser(prog='tl parent', usage=None, description='親Issueの担当、委任、正式レビュー、受入を管理。共通引数は操作名の前に指定する。', formatter_class=<class 'argparse.RawDescriptionHelpFormatter'>, conflict_handler='error', add_help=True)\n    def error(self, message: str) -> None:\n>       raise UsageError(message, self)\nE       parent.cli_impl.UsageError: unrecognized arguments: で作った input を agree --spec - に渡す。\n.agents/ops/parent/cli_impl.py:96: UsageError\nFAILED tests/e2e/agents_ops/test_agents_docs.py::test_parent_cli_help_examples_match_the_parser\n=================== 1 failed, 194 passed in 91.62s (0:01:31) ==================="
    }
  ]
}
