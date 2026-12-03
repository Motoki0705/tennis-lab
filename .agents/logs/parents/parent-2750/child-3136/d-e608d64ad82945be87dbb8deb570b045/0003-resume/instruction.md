## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T162051Z_40c694a4ad36_i3136-web-events-pilot-retry",
      "name": "i3136-web-events-pilot-retry",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 3991.156,
      "log": "[local path]",
      "log_excerpt": "web_events: 5 clip reviews failed; see report.json"
    },
    {
      "job_id": "20261201T162051Z_44b3269fea61_i3136-prepush-retry",
      "name": "i3136-prepush-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1225.087,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 280 passed in 283.74s (0:04:43) ========================\nPre-push pytest exited 0 in 289.64s"
    }
  ]
}
