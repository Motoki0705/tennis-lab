## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T172603Z_6936b41db0b6_rl-readiness-4370-final",
      "name": "rl-readiness-4370-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 403.016,
      "log": "[local path]",
      "log_excerpt": "964 nodes (902 run, 62 group) in ./knowledge/nodes — 0 error(s), 0 warning(s).\n0.20s call     tests/integration/tasks/event_vlm/test_rl_readiness_evaluation.py::test_pipeline_restarts_after_entropy_failure_and_joins_real_scores\n0.00s setup    tests/integration/tasks/event_vlm/test_rl_readiness_evaluation.py::test_pipeline_restarts_after_entropy_failure_and_joins_real_scores\n0.00s teardown tests/integration/tasks/event_vlm/test_rl_readiness_evaluation.py::test_pipeline_restarts_after_entropy_failure_and_joins_real_scores"
    }
  ]
}
