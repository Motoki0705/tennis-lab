## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T052810Z_cfd40d53f973_c18-cache-isolated-prepush",
      "name": "c18-cache-isolated-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 266.12,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 46%]\n....................                                                     [ 55%]\ntests/e2e/development/test_architecture_boundaries.py .................. [ 63%]\n..............................                                           [ 76%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 79%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 89%]\n.....................                                                    [ 99%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n======================= 223 passed in 260.95s (0:04:20) ========================\nPre-push pytest exited 0 in 265.91s"
    }
  ]
}
