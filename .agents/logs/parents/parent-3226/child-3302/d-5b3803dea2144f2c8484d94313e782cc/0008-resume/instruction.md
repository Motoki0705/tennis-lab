## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T015314Z_34b6de579db4_i3302-review-prepush",
      "name": "i3302-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 259.609,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 29%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 33%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 47%]\n.....................                                                    [ 60%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 60%]\ntests/e2e/development/test_license_documents.py ........................ [ 75%]\n.......                                                                  [ 79%]\ntests/e2e/development/test_readme_layout.py ............................ [ 96%]\n.....                                                                    [100%]\n\n======================= 163 passed in 254.07s (0:04:14) ========================\nPre-push pytest exited 0 in 259.39s"
    }
  ]
}
