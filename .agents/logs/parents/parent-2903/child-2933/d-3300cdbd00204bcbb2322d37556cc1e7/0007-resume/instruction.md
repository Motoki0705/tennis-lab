## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T065945Z_b3795f320c55_registry-c5-integration",
      "name": "registry-c5-integration",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3233.87,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/agents_ops/test_progression_repairs.py::test_repair_failure_details_include_attempt_and_unavailable_log_reason \n[gw5] [ 98%] PASSED tests/e2e/agents_ops/test_progression_repairs.py::test_repair_failure_details_include_attempt_and_unavailable_log_reason \ntests/e2e/agents_ops/test_parent_judgement_workflow.py::test_failed_prelaunch_can_be_retried_without_a_phantom_run[False] \n[gw2] [ 98%] PASSED tests/e2e/agents_ops/test_parent_judgement_workflow.py::test_failed_prelaunch_can_be_retried_without_a_phantom_run[False] \ntests/e2e/agents_ops/test_parent_judgement_workflow.py::test_failed_prelaunch_can_be_retried_without_a_phantom_run[True] \n[gw2] [ 98%] PASSED tests/e2e/agents_ops/test_parent_judgement_workflow.py::test_failed_prelaunch_can_be_retried_without_a_phantom_run[True] \ntests/e2e/agents_ops/test_parent_judgement_workflow.py::test_parent_can_verify_artifacts_from_an_ended_failed_turn \n[gw2] [ 99%] PASSED tests/e2e/agents_ops/test_parent_judgement_workflow.py::test_parent_can_verify_artifacts_from_an_ended_failed_turn \ntests/e2e/agents_ops/test_progression_cli.py::test_saved_terminal_review_recovers_after_controller_error \n[gw1] [ 99%] PASSED tests/e2e/agents_ops/test_progression_cli.py::test_saved_terminal_review_recovers_after_controller_error \n40.33s call     tests/e2e/agents_ops/test_review_retry.py::test_retry_after_503_obeys_current_head_ci[FAILURE]\n37.76s call     tests/e2e/agents_ops/test_parent_improvements.py::test_approved_manual_delegation_runs_once_and_failed_execution_is_not_accepted"
    }
  ]
}
