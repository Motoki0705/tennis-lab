## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T101258Z_917414a571c3_issue3721-review-regression",
      "name": "issue3721-review-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 332.162,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE   AssertionError: assert ['11111111-22...56b94169f858'] == ['11111111-22...aaaaaaaaaaaa']\n_______ test_start_failure_is_visible_and_continue_launches_a_fresh_unit _______\ntests/e2e/agents_ops/test_merge_gate_service.py:386: in test_start_failure_is_visible_and_continue_launches_a_fresh_unit\nE   KeyError: 'review_run_id'\n25.27s call     tests/e2e/agents_ops/test_progression_cli.py::test_saved_terminal_review_recovers_after_controller_error\nFAILED tests/e2e/agents_ops/test_progression_notifications.py::test_codex_uses_the_bound_thread_and_sends_one_line_once\nFAILED tests/e2e/agents_ops/test_merge_gate_service.py::test_start_failure_is_visible_and_continue_launches_a_fresh_unit\n================== 2 failed, 106 passed in 329.39s (0:05:29) ==================="
    },
    {
      "job_id": "20261207T101312Z_8604eaa6881c_issue3721-prepush",
      "name": "issue3721-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 186.891,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: .agents/ops/review/README.md: broken links: ['../parent/README.md#ワーカー終端通知 (missing anchor)']\ntests/e2e/agents_ops/test_agents_docs.py:185: AssertionError\nFAILED tests/e2e/agents_ops/test_agents_docs.py::test_relative_links_resolve[.agents/ops/review/README.md]\n=================== 1 failed, 194 passed in 87.22s (0:01:27) ==================="
    }
  ]
}
