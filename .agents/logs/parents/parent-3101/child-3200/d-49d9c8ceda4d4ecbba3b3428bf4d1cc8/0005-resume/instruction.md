## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T220702Z_c6a922bce66a_board-3212-major-regression",
      "name": "board-3212-major-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 226.873,
      "log": "[local path]",
      "log_excerpt": "20.36s call     tests/e2e/agents_ops/test_board.py::test_parent_lifecycle_names_and_board_failure_recovery"
    },
    {
      "job_id": "20261201T220703Z_a925599df7b0_board-3212-major-prepush",
      "name": "board-3212-major-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 286.01,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 120 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 25%]\n........................................................................ [ 85%]\n.............                                                            [ 96%]\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n============================= 120 passed in 55.72s =============================\nPre-push pytest exited 0 in 58.79s"
    }
  ]
}
