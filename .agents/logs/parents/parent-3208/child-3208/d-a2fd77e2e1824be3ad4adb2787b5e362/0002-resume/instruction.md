## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T194925Z_ca85865d6b15_worktree-expiry-e2e",
      "name": "worktree-expiry-e2e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 56.649,
      "log": "[local path]",
      "log_excerpt": "[gw0] [ 80%] PASSED tests/e2e/agents_ops/test_ops_control.py::test_other_registered_timers_require_their_failure_notification \n[gw1] [ 81%] PASSED tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_installs_failure_notification_and_enables_only_timer \ntests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[missing-template] \n[gw1] [ 84%] PASSED tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[missing-template] \ntests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[masked-instance] \n[gw1] [ 86%] PASSED tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[masked-instance] \ntests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[gh] \n[gw1] [ 96%] PASSED tests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[gh] \ntests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[queue] \ntests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[config] \n[gw3] [ 97%] PASSED tests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[config] \n[gw1] [ 97%] PASSED tests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[queue] "
    }
  ]
}
