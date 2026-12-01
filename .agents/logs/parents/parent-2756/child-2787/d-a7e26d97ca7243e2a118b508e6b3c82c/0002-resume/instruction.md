## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T044303Z_67239678afed_recipe-scene-regression-2787",
      "name": "recipe-scene-regression-2787",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1058.817,
      "log": "[local path]",
      "log_excerpt": "14.63s call     tests/e2e/tennis_scene/test_video_batch_cli.py::test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure[False]\n13.05s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]"
    },
    {
      "job_id": "20261129T044303Z_a3f17e252618_recipe-postgres-2787",
      "name": "recipe-postgres-2787",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 42.788,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n2.43s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n2.34s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_alembic_upgrade_downgrade_upgrade_and_metadata_match\n1.96s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_measured_override_replaces_default_rows_atomically\n1.81s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_geometry_cli_persists_and_exports_crossing_and_missing_landing_evidence\n1.32s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_cli_ingest_query_export_and_replay_in_postgres\n1.08s setup    tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n1.01s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_ingest_persists_unresolved_identity_with_clip_local_score\n0.93s call     tests/integration/tennis_scene/analytics/test_hitter_postgres.py::test_hitter_writer_validates_pin_and_round_trips_cli_exports\n0.79s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_concurrent_identical_ingests_share_one_graph\n0.57s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_ingest_rejects_contradictory_manual_rows_before_any_insert\n============================= 20 passed in 28.86s =============================="
    }
  ]
}
