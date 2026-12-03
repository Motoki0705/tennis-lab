## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T135020Z_9a9e59b422b8_dapt-prepush",
      "name": "dapt-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 323.155,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/agents_ops/test_agents_docs.py ............................... [ 13%]\n........................................................................ [ 46%]\n....................                                                     [ 55%]\ntests/e2e/development/test_architecture_boundaries.py .................. [ 63%]\n..............................                                           [ 77%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 79%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 90%]\n.....................                                                    [ 99%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================= 222 passed in 316.42s (0:05:16) ========================\nPre-push pytest exited 0 in 322.83s"
    }
  ]
}
