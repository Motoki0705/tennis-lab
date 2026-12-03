## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T164515Z_d49b4436b7a7_meiji-v6-identity-round2-prepush-retry",
      "name": "meiji-v6-identity-round2-prepush-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 252.744,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 281 passed in 247.56s (0:04:07) ========================\nPre-push pytest exited 0 in 252.44s"
    }
  ]
}
