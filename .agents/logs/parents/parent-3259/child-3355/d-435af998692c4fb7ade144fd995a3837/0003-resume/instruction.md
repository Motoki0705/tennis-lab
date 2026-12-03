## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T043129Z_9e637c32c944_issue-3355-worker-followup-e2e",
      "name": "issue-3355-worker-followup-e2e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 369.382,
      "log": "[local path]",
      "log_excerpt": "3.63s call     tests/e2e/agents_ops/test_worker_followup.py::test_monitor_start_or_exit_failure_notifies_the_parent_once[start-refused]\n3.52s call     tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_only_for_failure_or_follow_on_work[success-False]\n1.02s setup    tests/e2e/agents_ops/test_worker_followup.py::test_worker_result_failed_delivery_reappears_in_next_cli_response[route_unavailable]\n0.91s setup    tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_only_for_failure_or_follow_on_work[success-True]\n0.90s setup    tests/e2e/agents_ops/test_worker_followup.py::test_monitor_start_or_exit_failure_notifies_the_parent_once[killed-after-ready]\n0.89s setup    tests/e2e/agents_ops/test_worker_followup.py::test_worker_result_failed_delivery_reappears_in_next_cli_response[receiver_not_accepting]\n0.89s setup    tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_only_for_failure_or_follow_on_work[success-False]\n0.88s setup    tests/e2e/agents_ops/test_worker_followup.py::test_manual_result_notifies_without_wait_and_wait_acknowledges_it[runtime-failed]\n0.87s setup    tests/e2e/agents_ops/test_worker_followup.py::test_worker_result_failed_delivery_reappears_in_next_cli_response[notification_uncertain]\n0.86s setup    tests/e2e/agents_ops/test_worker_followup.py::test_resumed_worker_failure_records_a_terminal_notice\n0.85s setup    tests/e2e/agents_ops/test_worker_followup.py::test_ci_resumes_only_for_failure_or_follow_on_work[failure-False]\n0.83s setup    tests/e2e/agents_ops/test_worker_followup.py::test_monitor_start_or_exit_failure_notifies_the_parent_once[start-refused]"
    },
    {
      "job_id": "20261203T043129Z_58b51e536ca2_issue-3355-prepush",
      "name": "issue-3355-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 140.691,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 127 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 24%]\n........................................................................ [ 81%]\n....................                                                     [ 96%]\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n======================== 127 passed in 68.04s (0:01:08) ========================\nPre-push pytest exited 0 in 71.40s"
    }
  ]
}
