## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T020608Z_1bceda2ec3fb_pr3219-selfcheck-ops",
      "name": "pr3219-selfcheck-ops",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 3854.552,
      "log": "[local path]",
      "log_excerpt": "        assert resumed[\"delegation_id\"] == failed[\"delegation_id\"]\n            log_publication, \"publish_decisions\", lambda *a, **kw: {\"error\": None}\nE       AssertionError: parent-session: exactly one of CLAUDE_CODE_SESSION_ID / CODEX_SESSION_ID / ANTIGRAVITY_CONVERSATION_ID must identify this session; missing/ambiguous identity (do not ask the human for an ID)\n./tests/e2e/agents_ops/test_worker_log_recovery.py:686: AssertionError\nFAILED tests/e2e/development/test_javascript.py::test_explain_html_visuals_in_chromium\nFAILED tests/e2e/agents_ops/test_parent_runtime.py::test_handoff_rebinds_or_invalidates_owner_runtime[False]\nFAILED tests/e2e/agents_ops/test_parent_runtime.py::test_handoff_rebinds_or_invalidates_owner_runtime[True]\nFAILED tests/e2e/agents_ops/test_board_fence.py::test_owner_changes_wait_for_send_and_then_proceed[expiry]\nFAILED tests/e2e/agents_ops/test_board_messages.py::test_v8_board_inbox_and_name_follow_session_membership\nFAILED tests/e2e/agents_ops/test_worker_log_recovery.py::test_ended_release_records_reregistered_generation_under_lock\nFAILED tests/e2e/agents_ops/test_worker_log_recovery.py::test_cancel_and_publish_retry_leaves_no_publication_at_parent_exit\n================= 7 failed, 7473 passed in 3422.25s (0:57:02) =================="
    },
    {
      "job_id": "20261202T020754Z_d6c20beabf2f_pr3219-selfcheck-ci",
      "name": "pr3219-selfcheck-ci",
      "state": "cancelled",
      "exit_code": 143,
      "duration_seconds": 3635.132,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 7 reserved + 4 requested > 10 limit, memory_mib: 20560 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 24656 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 21584 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 24656 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 23632 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 25760 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 7 reserved + 4 requested > 10 limit, memory_mib: 20560 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 24576 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 25344 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 24576 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 25344 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 24576 reserved + 9216 requested > 26741 limit)"
    }
  ]
}
