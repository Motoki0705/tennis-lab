## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T201358Z_9c9277c971be_i3806-racket-final-prepush",
      "name": "i3806-racket-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 272.798,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 61%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 63%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 78%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 296 passed in 267.74s (0:04:27) ========================\nPre-push pytest exited 0 in 272.63s"
    },
    {
      "job_id": "20261207T201358Z_3c0d06161b90_i3806-racket-final-unit",
      "name": "i3806-racket-final-unit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 41.061,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 88%]\n........................................................................ [ 96%]\n.............................                                            [100%]\n============================= slowest 7 durations ==============================\n7.88s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\n7.34s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n4.17s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n0.98s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_the_boundary_detects_a_module_that_reads_the_gt\n0.72s call     tests/unit/tennis_scene/analytics/comparison/test_comparison.py::test_visual_hitter_exchange_moves_only_matched_test_shots[gt-visual]\n0.68s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_split_statistics_keep_point_opportunities_and_require_complete_games\n0.66s call     tests/unit/tennis_scene/analytics/test_statistics.py::test_geometry_conflict_and_observed_only_landing_population\n893 passed in 37.49s"
    },
    {
      "job_id": "20261207T201358Z_bbf7810979bd_i3806-racket-final-postgres",
      "name": "i3806-racket-final-postgres",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 45.725,
      "log": "[local path]",
      "log_excerpt": "\n-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html\n============================= slowest 8 durations ==============================\n10.69s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n5.36s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n4.83s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n4.81s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\n4.80s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n3.24s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_e_control_inference_is_independent_of_annotation_and_scoring_labels\n2.06s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\n1.54s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\n8 passed, 1 warning in 40.99s"
    }
  ]
}
