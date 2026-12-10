## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T102238Z_72ebdefc5197_parent-records-regressions",
      "name": "parent-records-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 0.001,
      "log": "[local path]",
      "log_excerpt": "local_jobs: resource admission failed: use env assignments without options for managed pytest"
    },
    {
      "job_id": "20261207T102238Z_e3764d16ef29_prepush",
      "name": "prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 246.613,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: .agents/memory/gotcha/blind-review-needs-clean-child-issue.md: [citation] citations[0]: symbol was not found\ntests/e2e/agents_ops/test_agents_docs.py:452: AssertionError\nFAILED tests/e2e/agents_ops/test_agents_docs.py::test_shared_memory_matches_the_generated_contract\n================== 1 failed, 417 passed in 242.06s (0:04:02) ==================="
    }
  ]
}
