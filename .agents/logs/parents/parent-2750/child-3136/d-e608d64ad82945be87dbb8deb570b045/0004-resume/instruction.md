## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T173212Z_22de26101cda_i3136-web-events-pilot-recover",
      "name": "i3136-web-events-pilot-recover",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4299.591,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 21608 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 24680 reserved + 9216 requested > 26741 limit)\nlocal_jobs: waiting for local resources (memory_mib: 20480 reserved + 9216 requested > 26741 limit)\n-V_G-QIA_gg__29bd3ce66e77f6fe__f000002850-000003175: reviewed\n-ygefQ6dXFc__8609b19949134194__f000002735-000003385: reviewed\nGRW4OUknRwg__f46ee0cfb3db53fd__f000036900-000037550: reviewed\nLJyPFRs3iJY__acae4df1880c2d14__f000006954-000007732: reviewed\n-6UwVW0DeO4__f056b9d6649bee3a__f000000496-000000821: reviewed\n59CmAhrjqi8__3428a9d2e22f0bdd__f000005020-000005409: reviewed\nHix3r2mbcRU__37502b651f1b3e3e__f000013723-000014502: reviewed\nnlz-1Tmxtb8__71d3c2563fa4036f__f000007701-000008480: reviewed\n{\"manifest\": \"[local path]", \"report\": \"[local path]", \"completed_clips\": 8}"
    },
    {
      "job_id": "20261201T173213Z_78e4260b44c8_i3136-prepush-normalization",
      "name": "i3136-prepush-normalization",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2252.161,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 280 passed in 248.50s (0:04:08) ========================\nPre-push pytest exited 0 in 253.47s"
    }
  ]
}
