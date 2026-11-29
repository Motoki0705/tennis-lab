## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T095101Z_3cf0c2065103_point-outcome-phase5-suites",
      "name": "point-outcome-phase5-suites",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 297.385,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 93%]\n.........................................                                [100%]\n============================= slowest 8 durations ==============================\n91.54s call     tests/unit/utils/configuration/test_discovery.py::test_configuration_modules_import_cold_in_either_order[modules0]\n84.93s call     tests/unit/utils/configuration/test_discovery.py::test_configuration_modules_import_cold_in_either_order[modules1]\n36.19s call     tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n5.59s call     tests/unit/utils/configuration/test_contracts.py::test_catalog_has_exact_source_declaration_parity\n1.91s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n1.69s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_measured_override_replaces_default_rows_atomically\n1.13s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_alembic_upgrade_downgrade_upgrade_and_metadata_match\n0.99s call     tests/integration/tennis_scene/analytics/test_ingest_postgres.py::test_cli_ingest_query_export_and_replay_in_postgres\n================= 617 passed, 18 warnings in 294.15s (0:04:54) ================="
    }
  ]
}
