## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T111913Z_9f7f3a31c570_board-3734-regression",
      "name": "board-3734-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 254.354,
      "log": "[local path]",
      "log_excerpt": "7.85s call     tests/e2e/agents_ops/test_worker_status_manual_runs.py::test_manual_cli_records_are_observed_across_launch_registration_and_redelegation[7-failed]"
    },
    {
      "job_id": "20261207T111913Z_f2670b1f04c6_board-3734-prepush",
      "name": "board-3734-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 87.598,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 53%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 194 passed in 83.82s (0:01:23) ========================\nPre-push pytest exited 0 in 87.37s"
    }
  ]
}
