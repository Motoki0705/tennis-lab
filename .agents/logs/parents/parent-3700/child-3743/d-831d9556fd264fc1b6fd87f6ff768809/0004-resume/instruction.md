## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T124847Z_7fed3494ac5a_parent-guidance-regression",
      "name": "parent-guidance-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 467.961,
      "log": "[local path]",
      "log_excerpt": "35.52s call     tests/e2e/agents_ops/test_progression_cli.py::test_saved_terminal_review_recovers_after_controller_error\n33.41s call     tests/e2e/agents_ops/test_parent_records_automation.py::test_child_can_merge_and_finish_while_audit_publication_fails\n23.34s call     tests/e2e/agents_ops/test_parent_completion_records.py::test_recorded_completion_and_failed_proposal_publication_are_independent[parent_self]"
    },
    {
      "job_id": "20261207T124847Z_2bc80ffd48c4_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 90.111,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 52%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 66%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 83%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 195 passed in 86.43s (0:01:26) ========================\nPre-push pytest exited 0 in 89.94s"
    }
  ]
}
