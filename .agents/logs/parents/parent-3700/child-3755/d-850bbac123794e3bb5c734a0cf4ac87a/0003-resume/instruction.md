## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T130148Z_bc4a65efc28d_3755-regression-final",
      "name": "3755-regression-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 189.717,
      "log": "[local path]",
      "log_excerpt": "32.86s call     tests/e2e/agents_ops/test_parent_records_automation.py::test_child_can_merge_and_finish_while_audit_publication_fails\n6.48s call     tests/e2e/agents_ops/test_parent_records_automation.py::test_publication_maintenance_failure_and_timeout_are_visible\n2.78s call     tests/e2e/agents_ops/test_ops_control.py::test_storage_timer_installs_failure_notification_and_enables_only_timer"
    },
    {
      "job_id": "20261207T130148Z_430b9f5d1eed_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 90.542,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 53%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 194 passed in 87.01s (0:01:27) ========================\nPre-push pytest exited 0 in 90.38s"
    },
    {
      "job_id": "20261207T130149Z_d32ecf9e7abd_3755-before-five-minutes",
      "name": "3755-before-five-minutes",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 312.375,
      "log": "[local path]",
      "log_excerpt": "\"awaiting_final\", \"error\": null, \"unpublished_count\": null}, {\"kind\": \"worker_log\", \"state\": \"ready\", \"stage\": \"receipt_verified\", \"error\": null, \"unpublished_count\": null}, {\"kind\": \"worker_log\", \"state\": \"captured\", \"stage\": \"awaiting_final\", \"error\": null, \"unpublished_count\": null}, {\"kind\": \"decision_log\", \"state\": \"pending\", \"stage\": \"regenerating\", \"error\": null, \"unpublished_count\": 418}]}"
    }
  ]
}
