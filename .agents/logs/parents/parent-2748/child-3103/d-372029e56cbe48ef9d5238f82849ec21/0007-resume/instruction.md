## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T141706Z_e6eaa093ebc3_issue-3103-prepush-mutation-tests",
      "name": "issue-3103-prepush-mutation-tests",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 233.897,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_contracts.py ....................... [ 67%]\n.....................                                                    [ 75%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 75%]\ntests/e2e/development/test_reference_camera_documentation.py ..          [ 76%]\ntests/integration/tasks/test_court_keypoint_contract_documentation.py .  [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 277 passed in 229.05s (0:03:49) ========================\nPre-push pytest exited 0 in 233.68s"
    }
  ]
}
