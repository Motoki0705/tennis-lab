## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T113229Z_7d6ab0460f23_registry-review-final",
      "name": "registry-review-final",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 4484.212,
      "log": "[local path]",
      "log_excerpt": "[gw3] [ 99%] PASSED tests/e2e/agents_ops/test_parent_lock_scope.py::test_failed_get_reacquires_and_releases_the_registry_lock \ntests/e2e/agents_ops/test_parent_session.py::test_child_key_conflict_and_duplicate_existing_fail_closed \n[gw0] [ 99%] PASSED tests/e2e/agents_ops/test_parent_session.py::test_child_key_conflict_and_duplicate_existing_fail_closed \ntests/e2e/agents_ops/test_parent_session.py::test_rechecking_revokes_agreement_and_missing_confirmation_fails \n[gw2] [ 99%] FAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_github_reads_do_not_hold_registry_lock[register] \n[gw0] [ 99%] PASSED tests/e2e/agents_ops/test_parent_session.py::test_rechecking_revokes_agreement_and_missing_confirmation_fails \n=================================== FAILURES ===================================\nE               KeyError: 3589715\ntests/e2e/agents_ops/test_parent_lock_scope.py:139: KeyError\n51.60s call     tests/e2e/agents_ops/test_parent_improvements.py::test_approved_manual_delegation_runs_once_and_failed_execution_is_not_accepted\nFAILED tests/e2e/agents_ops/test_parent_lock_scope.py::test_github_reads_do_not_hold_registry_lock[register]\n=========== 1 failed, 13413 passed, 4 skipped in 3606.58s (1:00:06) ============"
    }
  ]
}
