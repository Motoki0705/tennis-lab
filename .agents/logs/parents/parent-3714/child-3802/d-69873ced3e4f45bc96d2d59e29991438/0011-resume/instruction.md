## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T174334Z_904cdef104b7_issue-3802-b2-finish-v6",
      "name": "issue-3802-b2-finish-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 203.051,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nreviewed_sequence clips 69 shots 330\nauto clips 69 shots 425\nval complete\nsynthetic complete\nsynthetic complete"
    },
    {
      "job_id": "20261207T174334Z_598344b21fbb_issue-3802-b2-finish-regression",
      "name": "issue-3802-b2-finish-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 90.085,
      "log": "[local path]",
      "log_excerpt": "4.73s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n4.29s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n4.16s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\n3.49s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n1.93s teardown tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.68s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.61s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\n1.29s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_measured_override_replaces_default_rows_atomically\n1.28s call     tests/integration/tennis_scene/analytics/test_geometry_postgres.py::test_geometry_cli_persists_and_exports_crossing_and_missing_landing_evidence\n1.19s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_shot_analysis_means_and_miss_types_share_the_requested_condition\n1.05s call     tests/unit/tennis_scene/analytics/comparison/test_comparison.py::test_visual_hitter_exchange_moves_only_matched_test_shots[auto-rule]\n================== 881 passed, 1 warning in 83.87s (0:01:23) ==================="
    },
    {
      "job_id": "20261207T174334Z_2b1268be6c4d_issue-3802-b2-finish-prepush",
      "name": "issue-3802-b2-finish-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 262.967,
      "log": "[local path]",
      "log_excerpt": ".....................                                                    [ 78%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 296 passed in 257.94s (0:04:17) ========================\nPre-push pytest exited 0 in 262.80s\nreal 262.95\nuser 253.06\nsys 9.11"
    },
    {
      "job_id": "20261207T174514Z_6f65c9a634e4_issue-3802-b2-candidate-repro",
      "name": "issue-3802-b2-candidate-repro",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 262.479,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nsynthetic complete\nsynthetic complete\nsynthetic-3802/synthetic.json: OK\nsynthetic-3802/synthetic-line-calls.csv: OK\nsynthetic-62587/synthetic.json: OK\nsynthetic-62587/synthetic-line-calls.csv: OK"
    }
  ]
}
