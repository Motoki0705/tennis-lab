## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T161604Z_f72204ec092f_issue-3802-v6-final",
      "name": "issue-3802-v6-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 354.69,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 24576 reserved + 3072 requested > 26741 limit)\nreviewed_sequence clips 69 shots 330\nauto clips 69 shots 425"
    },
    {
      "job_id": "20261207T161605Z_6fab5c488397_issue-3802-regression",
      "name": "issue-3802-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 439.949,
      "log": "[local path]",
      "log_excerpt": "5.23s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n5.04s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\n4.52s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n3.75s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n1.97s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_shot_analysis_means_and_miss_types_share_the_requested_condition\n1.96s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.90s teardown tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.39s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_contact_conditions_and_score_deduplicate_at_different_units\n1.38s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_geometry_cli_persists_and_exports_crossing_and_missing_landing_evidence\n1.37s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_measured_override_replaces_default_rows_atomically\n1.27s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\n================== 822 passed, 1 warning in 97.99s (0:01:37) ==================="
    },
    {
      "job_id": "20261207T161642Z_fcd849a565f8_issue-3802-prepush",
      "name": "issue-3802-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 287.097,
      "log": "[local path]",
      "log_excerpt": ".....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 268.90s (0:04:28) ========================\nPre-push pytest exited 0 in 274.20s\nreal 274.38\nuser 256.08\nsys 10.16"
    }
  ]
}
