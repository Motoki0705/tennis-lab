## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T171341Z_94d4823a2f2b_corpus-prepush-root",
      "name": "corpus-prepush-root",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 317.462,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 73%]\n..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 425 passed in 310.14s (0:05:10) ========================\nPre-push pytest exited 0 in 317.11s"
    }
  ]
}
