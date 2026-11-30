## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T082222Z_004d80b0d2a3_point-outcome-main-integration",
      "name": "point-outcome-main-integration",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 571.104,
      "log": "[local path]",
      "log_excerpt": "143.77s call     tests/unit/utils/configuration/test_discovery.py::test_configuration_modules_import_cold_in_either_order[modules0]\n57.18s call     tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n8.08s call     tests/unit/utils/configuration/test_contracts.py::test_catalog_has_exact_source_declaration_parity\n2.62s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n2.18s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_geometry_cli_persists_and_exports_crossing_and_missing_landing_evidence\n2.07s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_alembic_upgrade_downgrade_upgrade_and_metadata_match\n2.01s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_measured_override_replaces_default_rows_atomically\n1.82s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_cli_ingest_query_export_and_replay_in_postgres\n1.62s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_predictions_replay_and_downgrade_leave_confirmed_ledger_intact\n1.06s call     tests/integration/tennis_scene/analytics/test_hitter_postgres.py::test_hitter_writer_validates_pin_and_round_trips_cli_exports\n0.95s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_ingest_persists_unresolved_identity_with_clip_local_score\n================= 614 passed, 18 warnings in 564.85s (0:09:24) ================="
    }
  ]
}
