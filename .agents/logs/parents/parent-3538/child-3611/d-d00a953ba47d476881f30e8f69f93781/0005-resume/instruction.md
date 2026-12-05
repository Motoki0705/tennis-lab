## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T141819Z_10379ffd2c61_positioning-review1-current-v6",
      "name": "positioning-review1-current-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 219.828,
      "log": "[local path]",
      "log_excerpt": "    \"net_error\": {\n    \"net_error\": 8,"
    },
    {
      "job_id": "20261205T141820Z_d845f9b2c829_positioning-review1-current-regression",
      "name": "positioning-review1-current-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 92.123,
      "log": "[local path]",
      "log_excerpt": "5.98s call     src/tennis_web/tests/test_sequence_api.py::test_read_api_selects_c16_by_each_matches_digest\n4.92s call     src/tennis_web/tests/test_read_api.py::test_read_api_uses_saved_generation_and_resolves_ends\n4.57s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\n4.10s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_comparison_replay_and_statistics_ignore_replaced_scoring_references\n4.06s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n3.87s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[hybrid]\n3.84s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[gt]\n3.81s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n3.75s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_comparison_scope_uses_the_same_cells_and_evidence\n3.45s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n3.40s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_stale_auto_generation\n================== 293 passed, 7 warnings in 88.91s (0:01:28) =================="
    },
    {
      "job_id": "20261205T141820Z_6af0f32db552_positioning-review1-current-prepush",
      "name": "positioning-review1-current-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 235.407,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 231.02s (0:03:51) ========================\nPre-push pytest exited 0 in 235.25s"
    }
  ]
}
