## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T104404Z_ca1ad022c11c_issue3721-review-fixes-e2e",
      "name": "issue3721-review-fixes-e2e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 335.475,
      "log": "[local path]",
      "log_excerpt": "23.17s call     tests/e2e/agents_ops/test_progression_cli.py::test_saved_terminal_review_recovers_after_controller_error"
    },
    {
      "job_id": "20261207T104405Z_f57970eac0ec_issue3721-review-fixes-prepush",
      "name": "issue3721-review-fixes-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 81.436,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 52%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 66%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 83%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 195 passed in 78.07s (0:01:18) ========================\nPre-push pytest exited 0 in 81.27s"
    }
  ]
}
