## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T082333Z_4a5a2cd2357c_analytics-postgres-3562",
      "name": "analytics-postgres-3562",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 56.119,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncreated: 4/4 workers\n4 workers [69 items]\n\n.....................................................................    [100%]\n============================= slowest 5 durations ==============================\n7.43s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n7.23s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n6.03s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n5.87s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n4.08s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n======================= 69 passed, 8 warnings in 46.55s ========================"
    },
    {
      "job_id": "20261205T082333Z_526cdf834914_prepush-3562",
      "name": "prepush-3562",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 252.487,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 74%]\n..................                                                       [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 79%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 440 passed in 248.01s (0:04:08) ========================\nPre-push pytest exited 0 in 252.33s"
    }
  ]
}
