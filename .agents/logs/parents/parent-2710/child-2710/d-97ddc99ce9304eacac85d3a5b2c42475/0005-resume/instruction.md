## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T174151Z_959bd431c9a7_court-weather-sun-prepush-probe",
      "name": "court-weather-sun-prepush-probe",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 299.783,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 48%]\n.........                                                                [ 52%]\ntests/e2e/development/test_architecture_boundaries.py .................. [ 61%]\n..............................                                           [ 75%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 78%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 89%]\n.....................                                                    [ 99%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n======================= 212 passed in 293.43s (0:04:53) ========================\nPre-push pytest exited 0 in 299.56s"
    }
  ]
}
