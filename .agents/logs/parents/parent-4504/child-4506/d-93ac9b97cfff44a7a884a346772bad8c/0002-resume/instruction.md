## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T145956Z_4e530856c41f_p4506-prepush",
      "name": "p4506-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 490.045,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 275 passed in 482.53s (0:08:02) ========================\nPre-push pytest exited 0 in 489.48s"
    },
    {
      "job_id": "20261212T145956Z_dfbef840ade7_p4506-analytics",
      "name": "p4506-analytics",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 163.581,
      "log": "[local path]",
      "log_excerpt": "tests/integration/tennis_scene/analytics/test_sequence_postgres.py .     [100%]\n\n============================= slowest 8 durations ==============================\n44.20s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n19.39s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n4.90s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n3.07s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_unprovable_legacy_events_require_a_new_ingest\n3.06s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_upgrade_replays_candidates_and_traces_a_held_point\n1.70s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_revision_0007_archives_and_restores_a_0006_score_snapshot\n0.08s teardown tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n0.06s teardown tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n=================== 6 passed, 3 warnings in 84.27s (0:01:24) ==================="
    },
    {
      "job_id": "20261212T145956Z_6016769a8bf1_p4506-main",
      "name": "p4506-main",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 166.598,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\nAssertionError"
    },
    {
      "job_id": "20261212T145957Z_44b9e0826b48_p4506-strict",
      "name": "p4506-strict",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1284.477,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\n./src/tennis_scene/analytics/db/migrations/env.py:30: SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\n{\"clip_count\": 69, \"estimation_mode\": \"strict\", \"fact_policy_selection\": \"strict\", \"fact_policy_sha256\": null, \"mode\": \"annotated_sequence\", \"snapshot_count\": 3304, \"statistics_version\": \"analytics_statistics.v20\", \"status\": \"complete\"}\n, \"generation\": \"53f4cdaef9e4db255a4fd55d311829006dd97575110d6f1078a9db0645d0b9ce\", \"held\": 2777, \"kind\": \"strict\", \"manifest\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\", \"seconds\": 1112.1, \"snapshot_rows\": {\"53f4cdaef9e4db255a4fd55d311829006dd97575110d6f1078a9db0645d0b9ce\": 3304}, \"source\": \"d6a393466929283ab156f08c4813f02264ca21ae\", \"version\": \"analytics_statistics.v20\"}"
    },
    {
      "job_id": "20261212T145957Z_6c82530c1db7_p4506-best",
      "name": "p4506-best",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1448.658,
      "log": "[local path]",
      "log_excerpt": "02a7093a2f65adc5b1ace53c7fee\": 3304}, \"source\": \"d6a393466929283ab156f08c4813f02264ca21ae\", \"target_holds\": {\"contact_not_certain\": 0, \"error_assessment_undetermined\": 0, \"human_score_not_confirmed\": 0, \"landing_line_call_unknown\": 0, \"point_contact_annotation_uncertain\": 0, \"point_contact_coverage_gap\": 0, \"serve_contact_uncertain\": 0}, \"traced_cells\": 1726, \"version\": \"analytics_statistics.v20\"}"
    }
  ]
}
