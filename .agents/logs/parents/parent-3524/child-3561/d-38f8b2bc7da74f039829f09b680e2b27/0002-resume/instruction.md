## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T080255Z_f72a3b21c866_i3561-acceptance",
      "name": "i3561-acceptance",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 162.574,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tennis_scene/analytics/test_metrics.py::test_terminal_cause_and_manual_error_assessment_keep_their_provenance\n0.00s teardown tests/unit/tennis_scene/analytics/outcome_gt/test_line_calls.py::test_low_policy_adds_the_miss_and_its_margin_band_error\n0.00s call     tests/unit/tennis_scene/analytics/test_metrics.py::test_terminal_cause_and_manual_error_assessment_keep_their_provenance\n0.00s teardown tests/unit/tennis_scene/analytics/point_outcome/test_evaluation.py::test_terminal_error_quantiles_use_absolute_offsets_in_each_timebase"
    },
    {
      "job_id": "20261205T080255Z_0e87a7f60b85_prepush",
      "name": "prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 297.972,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: .agents/memory/gotcha/cache-compat-table-cross-pr-break.md: [citation] citations[0]: symbol was not found\ntests/e2e/agents_ops/test_agents_docs.py:451: AssertionError\nFAILED tests/e2e/agents_ops/test_agents_docs.py::test_shared_memory_matches_the_generated_contract\n================== 1 failed, 439 passed in 292.93s (0:04:52) ==================="
    }
  ]
}
