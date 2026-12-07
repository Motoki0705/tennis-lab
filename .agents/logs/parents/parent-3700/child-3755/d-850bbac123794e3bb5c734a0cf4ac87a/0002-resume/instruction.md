## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T125107Z_a1e1728fb769_3755-final-sweep",
      "name": "3755-final-sweep",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 467.659,
      "log": "[local path]",
      "log_excerpt": " \"decision_log\", \"state\": \"pending\", \"stage\": \"regenerating\", \"error\": null, \"unpublished_count\": 418}], \"published_events_3700\": 0, \"maintenance\": {\"status\": \"partial\", \"stage\": \"finished\", \"parent\": 3714, \"checked\": 2, \"total\": 92, \"error\": \"maintenance_budget_exhausted\", \"updated_at\": \"2026-12-07T12:55:24.488806+00:00\", \"unchecked\": 90}, \"merge_head\": \"873b9b98eb105d082e8edad95f289c159c734fc3\"}\nrker_log\", \"state\": \"captured\", \"stage\": \"awaiting_final\", \"error\": null, \"unpublished_count\": null}], \"published_events_3700\": 421, \"maintenance\": {\"status\": \"partial\", \"stage\": \"finished\", \"parent\": 3700, \"checked\": 1, \"total\": 92, \"error\": \"maintenance_budget_exhausted\", \"updated_at\": \"2026-12-07T12:58:54.311533+00:00\", \"unchecked\": 91}, \"merge_head\": \"627258b0e5d058bc3dde73ce137432d2e9a67f33\"}"
    },
    {
      "job_id": "20261207T125107Z_82607cf0f223_3755-final-target",
      "name": "3755-final-target",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 260.784,
      "log": "[local path]",
      "log_excerpt": "\"awaiting_final\", \"error\": null, \"unpublished_count\": null}, {\"kind\": \"worker_log\", \"state\": \"ready\", \"stage\": \"receipt_verified\", \"error\": null, \"unpublished_count\": null}, {\"kind\": \"worker_log\", \"state\": \"captured\", \"stage\": \"awaiting_final\", \"error\": null, \"unpublished_count\": null}, {\"kind\": \"decision_log\", \"state\": \"pending\", \"stage\": \"regenerating\", \"error\": null, \"unpublished_count\": 418}]}\n {\"kind\": \"worker_log\", \"state\": \"captured\", \"stage\": \"awaiting_final\", \"error\": null, \"unpublished_count\": null}], \"published_events_3700\": 421, \"maintenance\": {\"status\": \"failed\", \"stage\": \"finished\", \"parent\": 3700, \"checked\": 1, \"total\": 1, \"error\": \"publication_failed\", \"updated_at\": \"2026-12-07T12:55:26.489171+00:00\", \"unchecked\": 0}, \"merge_head\": \"55037e103843a48719fc4355ee5a2e4784903121\"}"
    },
    {
      "job_id": "20261207T125301Z_296f90c692cc_3755-regress-verified",
      "name": "3755-regress-verified",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 340.027,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE           AttributeError: <module 'decision_logs.publication_policy' from './.agents/ops/decision_logs/publication_policy.py'> has no attribute 'generate'\ntests/e2e/agents_ops/test_decision_publication.py:1753: AttributeError\nE           AttributeError: <module 'decision_logs.publication_policy' from './.agents/ops/decision_logs/publication_policy.py'> has no attribute 'generate'\ntests/e2e/agents_ops/test_decision_publication.py:1793: AttributeError\n28.68s call     tests/e2e/agents_ops/test_parent_records_automation.py::test_child_can_merge_and_finish_while_audit_publication_fails\n5.22s call     tests/e2e/agents_ops/test_parent_records_automation.py::test_publication_maintenance_failure_and_timeout_are_visible\nFAILED tests/e2e/agents_ops/test_decision_publication.py::test_renderer_upgrade_uses_the_same_readme_only_publication_exception\nFAILED tests/e2e/agents_ops/test_decision_publication.py::test_renderer_upgrade_does_not_excuse_an_unconfirmed_publication\n2 failed, 556 passed in 189.85s (0:03:09)"
    },
    {
      "job_id": "20261207T125302Z_3faa0b9b5ea2_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 102.031,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 53%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 194 passed in 95.98s (0:01:35) ========================\nPre-push pytest exited 0 in 100.33s"
    }
  ]
}
