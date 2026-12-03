## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T042556Z_be519561bf29_i3136-offline-finalize",
      "name": "i3136-offline-finalize",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 743.71,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 7 reserved + 4 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 18432 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 4 requested > 10 limit, memory_mib: 21504 reserved + 9216 requested > 26741 limit)\n{\"manifest\": \"[local path]", \"report\": \"[local path]", \"partial\": true, \"completed_clips\": 258}"
    },
    {
      "job_id": "20261202T042850Z_c368bce79044_i3136-partial-prepush",
      "name": "i3136-partial-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 837.517,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 280 passed in 261.07s (0:04:21) ========================\nPre-push pytest exited 0 in 266.29s"
    }
  ]
}
