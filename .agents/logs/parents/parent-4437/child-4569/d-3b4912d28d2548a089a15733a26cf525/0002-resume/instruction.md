## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T195807Z_12359959a166_i4569-prepush-8769baba1",
      "name": "i4569-prepush-8769baba1",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 83.405,
      "log": "[local path]",
      "log_excerpt": "________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\nImportError while importing test module './tests/unit/utils/configuration/test_audit.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\nImportError while importing test module './tests/unit/utils/configuration/test_contracts.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\nERROR tests/unit/utils/configuration/test_audit.py\nERROR tests/unit/utils/configuration/test_contracts.py\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 34.22s =============================="
    },
    {
      "job_id": "20261212T195807Z_778a6dc1ba57_i4569-ball-tests-8769baba1",
      "name": "i4569-ball-tests-8769baba1",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1196.532,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_temporal_heatmap_metrics.py::test_location_errors_are_not_gated_and_empty_support_is_null\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_holdout_metrics.py::test_adopted_mask_excludes_untrusted_coordinates_from_errors_and_recall\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[-1]\n0.00s teardown tests/unit/tasks/ball_detection/data/components/test_source_mix_sampler.py::test_invalid_weights_fail[inf]\nFAILED tests/unit/tasks/ball_detection/training/test_sequential_recovery.py::test_campaign_resumes_without_lost_benchmark_and_keeps_stage_budgets[None]\nFAILED tests/unit/tasks/ball_detection/training/test_sequential_recovery.py::test_campaign_resumes_without_lost_benchmark_and_keeps_stage_budgets[source]\nFAILED tests/unit/tasks/ball_detection/training/test_sequential_recovery.py::test_campaign_resumes_without_lost_benchmark_and_keeps_stage_budgets[budget]\nFAILED tests/unit/tasks/ball_detection/training/test_sequential_recovery.py::test_campaign_resumes_without_lost_benchmark_and_keeps_stage_budgets[checkpoint]\nFAILED tests/unit/tasks/ball_detection/training/test_sequential_recovery.py::test_campaign_resumes_without_lost_benchmark_and_keeps_stage_budgets[download]\n====== 5 failed, 1162 passed, 5 skipped, 24 warnings in 178.95s (0:02:58) ======"
    }
  ]
}
