## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T004210Z_902ad2ee7f3c_meiji-v6-observations-prepush-retry",
      "name": "meiji-v6-observations-prepush-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1100.627,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 293 passed in 272.05s (0:04:32) ========================\nPre-push pytest exited 0 in 277.33s\n\nreal\t1m20.919s\nuser\t0m27.892s\nsys\t0m5.561s"
    }
  ]
}
