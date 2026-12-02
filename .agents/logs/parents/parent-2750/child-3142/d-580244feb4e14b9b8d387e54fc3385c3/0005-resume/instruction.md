## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T091756Z_1a1f02a7c4d9_i3142-teacher-rebuild-r1",
      "name": "i3142-teacher-rebuild-r1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 375.347,
      "log": "[local path]",
      "log_excerpt": "blind_generate: 40 candidate(s)\nadjudicate: 18 candidate(s)\nregenerate: 8 candidate(s)\naudit: 30 candidate(s)\nrepair: 8 candidate(s)\nreaudit: 8 candidate(s)\n/home/kamimura/projects/tennis-lab/data/event_vlm/meiji-v4-teachers-v1/.round1-rebuild/pilot"
    },
    {
      "job_id": "20261202T091756Z_aa831bb0eb68_i3142-teacher-prepush-r1",
      "name": "i3142-teacher-prepush-r1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 476.604,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 292 passed in 466.75s (0:07:46) ========================\nPre-push pytest exited 0 in 475.32s"
    }
  ]
}
