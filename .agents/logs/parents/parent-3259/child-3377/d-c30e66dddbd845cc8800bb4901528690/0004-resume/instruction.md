## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T062623Z_da902d2abb5d_3377-major-prepush",
      "name": "3377-major-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 88.206,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 16%]\n........................................................................ [ 53%]\n....................                                                     [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 66%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 191 passed in 84.61s (0:01:24) ========================\nPre-push pytest exited 0 in 88.02s"
    }
  ]
}
