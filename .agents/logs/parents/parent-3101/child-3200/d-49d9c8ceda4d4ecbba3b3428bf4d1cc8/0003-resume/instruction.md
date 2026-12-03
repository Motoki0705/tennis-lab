## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T213118Z_dbcf62eeafe5_board-3200-regression-confirm",
      "name": "board-3200-regression-confirm",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 185.782,
      "log": "[local path]",
      "log_excerpt": "20.36s call     tests/e2e/agents_ops/test_board.py::test_parent_lifecycle_names_and_board_failure_recovery\n7.39s call     tests/e2e/agents_ops/test_board_doorbell.py::test_held_failure_after_register_keeps_assignment_and_reports_next_start"
    },
    {
      "job_id": "20261201T213118Z_7c4decc7caa1_board-3200-prepush-confirm",
      "name": "board-3200-prepush-confirm",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 75.065,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 120 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 25%]\n........................................................................ [ 85%]\n.............                                                            [ 96%]\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n======================== 120 passed in 71.76s (0:01:11) ========================\nPre-push pytest exited 0 in 74.90s"
    }
  ]
}
