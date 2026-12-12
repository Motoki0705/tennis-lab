## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T202840Z_c4ba5f142459_i4571-pose-rebind",
      "name": "i4571-pose-rebind",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1950.559,
      "log": "[local path]",
      "log_excerpt": "      \"filesystem_unit\": null,\n      \"checked_roots\": 0,\n      \"excluded_ancestor_roots\": 0,\n      \"excluded_outside_roots\": 0,\n      \"inspection_enabled\": false\n    }\n  },\n  \"usage\": {\n    \"busy\": [],\n    \"unknown\": []\n  }\n}"
    },
    {
      "job_id": "20261212T202841Z_031941fd72ab_i4571-pose-regressions",
      "name": "i4571-pose-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 453.924,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[usage_limit-429 insufficient_quota; purchase more credits-False]\n0.00s teardown tests/unit/tasks/person_tracking/review/test_review.py::test_axis_or_observation_mask_conflicts_fail_closed[selected]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[invalid_output-schema invalid at frame 429-False]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[cli_error-403 unauthorized-False]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[usage_limit-429 insufficient_quota; purchase more credits-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[runtime_error-HTTP 503 Service Unavailable-True]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[cli_error-403 unauthorized-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[usage_limit-429 rate limit reached-True]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[timeout--True]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[capacity_blocked-storage unavailable-False]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[timeout--True]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[capacity_blocked-storage unavailable-False]"
    },
    {
      "job_id": "20261212T202841Z_98e6b1d449f7_i4571-pose-prepush",
      "name": "i4571-pose-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 266.362,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 261.37s (0:04:21) ========================\nPre-push pytest exited 0 in 266.19s"
    }
  ]
}
