## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T165737Z_9e7f48b86648_postgres-3610-round2",
      "name": "postgres-3610-round2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 60.458,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n11.11s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n9.53s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n6.29s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[linked_point]\n5.04s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\n5.01s call     src/tennis_web/tests/test_read_api.py::test_read_api_uses_saved_generation_and_resolves_ends\n4.21s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n2.70s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_unprovable_legacy_events_require_a_new_ingest\n1.06s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_duplicate_point_combines_the_two_clips_at_the_shared_serve[manual_first]\n1.01s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_duplicate_point_combines_the_two_clips_at_the_shared_serve[shared_second]\n0.67s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_revision_0007_archives_and_restores_a_0006_score_snapshot\n======================= 10 passed, 3 warnings in 52.95s ========================"
    },
    {
      "job_id": "20261205T165737Z_a619c2a679a8_v6-3610-round2",
      "name": "v6-3610-round2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 66.524,
      "log": "[local path]",
      "log_excerpt": "    \"current_attempts\": 77,\n    \"removed_attempt_ids\": [\n      3,\n      4,\n      20,\n      30,\n      37,\n      60\n    ],\n    \"added_attempt_ids\": []\n  }\n}"
    },
    {
      "job_id": "20261205T165738Z_686c5b092871_prepush-3610-round2",
      "name": "prepush-3610-round2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 240.567,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 235.60s (0:03:55) ========================\nPre-push pytest exited 0 in 240.42s"
    }
  ]
}
