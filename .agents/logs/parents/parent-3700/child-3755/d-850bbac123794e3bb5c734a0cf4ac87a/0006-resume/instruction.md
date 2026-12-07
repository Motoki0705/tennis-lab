## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T140527Z_90020c09065c_3755-final-regression",
      "name": "3755-final-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 105.18,
      "log": "[local path]",
      "log_excerpt": "31.48s call     tests/e2e/agents_ops/test_parent_records_automation.py::test_child_can_merge_and_finish_while_audit_publication_fails\n5.85s call     tests/e2e/agents_ops/test_parent_records_automation.py::test_publication_maintenance_failure_and_timeout_are_visible"
    },
    {
      "job_id": "20261207T140527Z_34f8f31e0ede_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 87.308,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 53%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 194 passed in 84.04s (0:01:24) ========================\nPre-push pytest exited 0 in 87.14s"
    },
    {
      "job_id": "20261207T140527Z_73be38ed84c9_3755-repeat-handoff",
      "name": "3755-repeat-handoff",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 61.321,
      "log": "[local path]",
      "log_excerpt": "{\"attempt\": 1, \"wall\": 49.637, \"record_additions_3700\": 429, \"decision_remaining_3700\": [], \"remaining_parents\": 6, \"parent_error_3700\": null, \"worker_errors_3700\": [\"private_identifier\"], \"report\": {\"error\": \"publication_failed\", \"parent\": 3700}, \"publication_error\": \"publication_failed\", \"github\": {\"create\": 3, \"merge\": 3}}"
    }
  ]
}
