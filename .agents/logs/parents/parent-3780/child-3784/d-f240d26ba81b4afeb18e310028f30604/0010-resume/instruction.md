## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T235846Z_f0bd15c5e25e_scene-store-main-after-3833-control",
      "name": "scene-store-main-after-3833-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 266.579,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261208T000244Z_8f9fa16c52d6_scene-store-after-3833-candidate",
      "name": "scene-store-after-3833-candidate",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 265.661,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261208T000244Z_d287dbddf2a6_scene-store-three-analytics-configurations",
      "name": "scene-store-three-analytics-configurations",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 173.45,
      "log": "[local path]",
      "log_excerpt": "Evidence directory run.ePVzkfsK\n{\n  \"owner_team_id\": 1,\n  \"match_context_id\": 1,\n  \"ingest_run_id\": 1\n}\nauto-gt-upgrade\nauto-gt-schema\nauto-ingest\nPreparation exited 1. See the private evidence directory."
    },
    {
      "job_id": "20261208T000244Z_df16a2d0d80a_scene-store-merged-postgres-regressions",
      "name": "scene-store-merged-postgres-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 259.134,
      "log": "[local path]",
      "log_excerpt": "E           AttributeError: 'ClipManifest' object has no attribute 'dataset_id'\nsrc/tennis_scene/analytics/ingest/auto.py:248: AttributeError\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_mixed_contact_producers_are_rejected_at_ingest_and_fact_read\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_fitted_contact_is_shared_by_point_geometry_and_hitter\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_e_control_inference_is_independent_of_annotation_and_scoring_labels\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\nFAILED src/tennis_web/tests/test_read_api.py::test_read_api_rejects_stale_auto_generation\n============= 9 failed, 68 passed, 4 warnings in 232.94s (0:03:52) ============="
    },
    {
      "job_id": "20261208T000303Z_a3db9f0750a2_scene-store-committed-prepush",
      "name": "scene-store-committed-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 298.728,
      "log": "[local path]",
      "log_excerpt": "E       AssertionError: forbidden tennis-scene dependencies:\ntests/e2e/development/test_architecture_boundaries.py:2239: AssertionError\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/e2e/agents_ops/test_agents_docs.py::test_shared_memory_matches_the_generated_contract\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_dependency_boundaries[analytics]\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 5 failed, 420 passed in 293.13s (0:04:53) ==================="
    }
  ]
}
