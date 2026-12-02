## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T162930Z_562fe1a34bab_research-session-prepush",
      "name": "research-session-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 108.76,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_ci_test_lanes.py ............................ [ 58%]\n......                                                                   [ 61%]\ntests/integration/github/test_automation_config.py ..................... [ 69%]\n.............                                                            [ 74%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 74%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 255 passed in 103.79s (0:01:43) ========================\nPre-push pytest exited 0 in 108.34s"
    }
  ]
}
