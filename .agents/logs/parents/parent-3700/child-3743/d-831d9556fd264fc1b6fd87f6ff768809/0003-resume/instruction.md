## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T123621Z_6af854fcb5d7_parent-guidance-regression",
      "name": "parent-guidance-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 497.457,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/e2e/agents_ops/test_project_progress.py::test_invalid_specs_and_unaccepted_work_are_rejected[spec0]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_schema_identity_and_permissions_fail_before_writes[archived]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_schema_identity_and_permissions_fail_before_writes[identity]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_schema_identity_and_permissions_fail_before_writes[hierarchy]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_invalid_specs_and_unaccepted_work_are_rejected[spec1]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_invalid_specs_and_unaccepted_work_are_rejected[spec2]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_invalid_specs_and_unaccepted_work_are_rejected[spec3]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_invalid_specs_and_unaccepted_work_are_rejected[spec4]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_invalid_specs_and_unaccepted_work_are_rejected[spec5]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_invalid_specs_and_unaccepted_work_are_rejected[spec6]\nFAILED tests/e2e/agents_ops/test_project_progress.py::test_initial_requires_every_issue_and_dropped_writes_do_not_succeed\n================== 25 failed, 463 passed in 416.24s (0:06:56) =================="
    },
    {
      "job_id": "20261207T123621Z_1b3da9fdc05e_prepush",
      "name": "prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 78.28,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: .agents/memory/gotcha/parent-registry-race-during-launch.md: [citation] citations[1]: symbol was not found\ntests/e2e/agents_ops/test_agents_docs.py:452: AssertionError\nFAILED tests/e2e/agents_ops/test_agents_docs.py::test_shared_memory_matches_the_generated_contract\n=================== 1 failed, 194 passed in 74.79s (0:01:14) ==================="
    }
  ]
}
