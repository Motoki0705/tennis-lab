## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T091355Z_0ab1d2164646_registry-lock-verification",
      "name": "registry-lock-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2784.604,
      "log": "[local path]",
      "log_excerpt": "[gw0] [ 99%] PASSED tests/e2e/agents_ops/test_issue_content_edits.py::test_graphql_failure_is_never_partial_success[transport] \ntests/e2e/agents_ops/test_issue_content_edits.py::test_graphql_failure_is_never_partial_success[partial_graphql] \n[gw0] [ 99%] PASSED tests/e2e/agents_ops/test_issue_content_edits.py::test_graphql_failure_is_never_partial_success[partial_graphql] \ntests/e2e/agents_ops/test_parent_lock_scope.py::test_failed_get_reacquires_and_releases_the_registry_lock \ntests/e2e/agents_ops/test_parent_session.py::test_child_key_conflict_and_duplicate_existing_fail_closed \n[gw3] [ 99%] PASSED tests/e2e/agents_ops/test_parent_lock_scope.py::test_failed_get_reacquires_and_releases_the_registry_lock \n[gw5] [ 99%] PASSED tests/e2e/agents_ops/test_parent_session.py::test_child_key_conflict_and_duplicate_existing_fail_closed \ntests/e2e/agents_ops/test_parent_session.py::test_rechecking_revokes_agreement_and_missing_confirmation_fails \n[gw5] [ 99%] PASSED tests/e2e/agents_ops/test_parent_session.py::test_rechecking_revokes_agreement_and_missing_confirmation_fails \n33.10s call     tests/e2e/agents_ops/test_parent_improvements.py::test_approved_manual_delegation_runs_once_and_failed_execution_is_not_accepted\n26.14s call     tests/e2e/agents_ops/test_review_retry.py::test_retry_recovers_latest_failure_after_same_round_capacity_deferral\n25.95s call     tests/e2e/agents_ops/test_review_retry.py::test_retry_after_503_obeys_current_head_ci[FAILURE]"
    }
  ]
}
