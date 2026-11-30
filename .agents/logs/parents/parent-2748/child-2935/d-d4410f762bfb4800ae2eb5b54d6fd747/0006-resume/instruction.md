## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T024845Z_449830190609_c2-c1-final-v5",
      "name": "c2-c1-final-v5",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 359.606,
      "log": "[local path]",
      "log_excerpt": "  \"team_mapping_comparison\": {\n    \"agreement\": 84680,\n    \"clips\": 69,\n    \"compared\": 84680,\n    \"unit\": \"clip_frame_court_side_with_both_labels\"\n  }\n}\nrepro_elapsed_seconds=352.44\n../parent-2748-issue-2935-record/knowledge/runs/run-i2935-v5-analytics-modes/derive_links.py: OK\n../parent-2748-issue-2935-record/knowledge/runs/run-i2935-v5-analytics-modes/repro.sh: OK\n../parent-2748-issue-2935-record/knowledge/runs/run-i2935-v5-analytics-modes/summarize.py: OK\n../parent-2748-issue-2935-record/knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json: OK"
    },
    {
      "job_id": "20261130T024845Z_fee4ab31ec14_c2-c1-final-pg",
      "name": "c2-c1-final-pg",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 74.869,
      "log": "[local path]",
      "log_excerpt": "10.60s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n4.88s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n4.42s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n3.63s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n2.96s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_detached_auto_links_for_native_annotated_release\n2.87s call     tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_statistics_record_the_run_policy_and_trace_gt_labels\n================== 37 passed, 7 warnings in 62.27s (0:01:02) ===================\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nNo new upgrade operations detected.\ndb_check_seconds=3.68\n0005 (head)"
    },
    {
      "job_id": "20261130T024845Z_4a7e184f237d_c2-c1-final-architecture",
      "name": "c2-c1-final-architecture",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 197.974,
      "log": "[local path]",
      "log_excerpt": "======================== 48 passed in 80.90s (0:01:20) =========================\n============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.1.1, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 11 items\n\ntests/integration/tennis_scene/test_identity_linking_batch.py .......... [ 90%]\n.                                                                        [100%]\n\n======================== 11 passed in 109.40s (0:01:49) ========================"
    }
  ]
}
