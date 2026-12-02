## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T161241Z_8d9869489fb1_vlm-control-token-prepush",
      "name": "vlm-control-token-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 224.535,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/agents_ops/test_agents_docs.py ............................... [ 14%]\n........................................................................ [ 49%]\n........                                                                 [ 52%]\ntests/e2e/development/test_architecture_boundaries.py .................. [ 61%]\n..............................                                           [ 75%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 78%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 89%]\n.....................                                                    [ 99%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================= 210 passed in 219.60s (0:03:39) ========================\nPre-push pytest exited 0 in 224.24s"
    }
  ]
}
