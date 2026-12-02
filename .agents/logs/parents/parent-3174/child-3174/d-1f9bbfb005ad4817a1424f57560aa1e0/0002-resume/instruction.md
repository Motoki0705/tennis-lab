## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T163526Z_ad877e08e71e_worktree-cleanup-3174-e2e",
      "name": "worktree-cleanup-3174-e2e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 133.742,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_installs_failure_notification_and_enables_only_timer \n[gw2] [ 83%] PASSED tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_installs_failure_notification_and_enables_only_timer \ntests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[missing-template] \n[gw2] [ 85%] PASSED tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[missing-template] \ntests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[masked-instance] \n[gw2] [ 86%] PASSED tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_refuses_unavailable_failure_notification[masked-instance] \ntests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[queue] \n[gw3] [ 97%] PASSED tests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[queue] \ntests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[gh] \ntests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[config] \n[gw2] [ 99%] PASSED tests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[gh] \n[gw0] [100%] PASSED tests/e2e/agents_ops/test_cleanup.py::test_failures_are_not_silent[config] "
    }
  ]
}
