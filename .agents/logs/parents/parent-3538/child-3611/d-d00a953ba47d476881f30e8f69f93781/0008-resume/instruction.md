## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T172901Z_3d7f26c7fe94_positioning-main-v6",
      "name": "positioning-main-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 332.264,
      "log": "[local path]",
      "log_excerpt": "    \"net_error\": {\n    \"net_error\": 8,"
    },
    {
      "job_id": "20261205T172901Z_6f9614f5af1d_positioning-main-regression",
      "name": "positioning-main-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 119.353,
      "log": "[local path]",
      "log_excerpt": "6.15s call     src/tennis_web/tests/test_sequence_api.py::test_read_api_selects_c16_by_each_matches_digest\n5.08s call     src/tennis_web/tests/test_read_api.py::test_read_api_uses_saved_generation_and_resolves_ends\n4.85s call     src/tennis_web/tests/test_sequence_api.py::test_reviewed_sequence_serves_the_same_point_as_analytics[two_openings_one_hold]\n4.71s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_comparison_replay_and_statistics_ignore_replaced_scoring_references\n4.04s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_stale_auto_generation\n4.00s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[gt]\n3.99s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_a_saved_generation_after_geometry_changes[hybrid]\n3.88s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n3.79s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n3.58s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n3.38s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n================= 325 passed, 7 warnings in 102.13s (0:01:42) =================="
    },
    {
      "job_id": "20261205T172901Z_ff5b8707bca8_positioning-main-prepush",
      "name": "positioning-main-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 237.802,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 233.25s (0:03:53) ========================\nPre-push pytest exited 0 in 237.64s"
    }
  ]
}
