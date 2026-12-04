## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T095859Z_9b9ecf4bf6a6_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 73.902,
      "log": "[local path]",
      "log_excerpt": "......                                                                   [ 54%]\ntests/integration/github/test_automation_config.py ..................... [ 61%]\n.............                                                            [ 65%]\ntests/e2e/development/test_sync_github_labels.py ....................... [ 73%]\n..................                                                       [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 89%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================== 304 passed in 70.82s (0:01:10) ========================\nPre-push pytest exited 0 in 73.75s"
    }
  ]
}
