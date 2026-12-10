## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T223414Z_550bca020129_scene-store-web-candidate",
      "name": "scene-store-web-candidate",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 219.32,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261207T223626Z_41f666444515_scene-store-source-publication-regressions",
      "name": "scene-store-source-publication-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 0.101,
      "log": "[local path]",
      "log_excerpt": "local_jobs: resource admission failed: the pytest worker estimate exceeds the requested resources (memory_mib: 0 reserved + 7168 requested > 5200 limit)"
    },
    {
      "job_id": "20261207T224044Z_8a0b05153836_scene-store-auto-analytics-regressions",
      "name": "scene-store-auto-analytics-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 14.232,
      "log": "[local path]",
      "log_excerpt": "E               ValueError: v2 ball_3d must be zero in invalid frames\nsrc/tennis_scene/schema.py:220: ValueError\nE       AssertionError: analytics: Ingest run has an unsupported SceneResult version\ntests/integration/tennis_scene/analytics/test_auto_postgres.py:101: AssertionError\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_held_rule_winner_produces_a_score_rate_interval_without_gt\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_inference_is_independent_of_annotation_and_scoring_labels\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_stream_evidence_preserves_content_across_database_insert_orders\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\nFAILED tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_model_stream_is_registered_in_its_own_input_scope\n========================= 7 failed, 1 passed in 6.92s =========================="
    },
    {
      "job_id": "20261207T225003Z_033118f10b01_scene-store-identity-outcomes-db",
      "name": "scene-store-identity-outcomes-db",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 77.97,
      "log": "[local path]",
      "log_excerpt": ">       assert \"Match file checksum mismatch\" in _fails(capsys, *stored.store_args())\nE       AssertionError: assert 'Match file checksum mismatch' in 'analytics: match_001/clip_009/e001: visual observation and GT differ\\n'\n        +  where 'analytics: match_001/clip_009/e001: visual observation and GT differ\\n' = _fails(<_pytest.capture.CaptureFixture object at 0x72c3cf7f2690>, *['outcome-gt', 'store', '--match-directory', '[local path]', '--manifest-sha256', 'e612d00561521d7a83c6beef5147829d4ac5d3dad4621a56c8178cf385a07e8a', ...])\nE        +      where store_args = _Stored(inputs=IngestFixture(root=PosixPath('[local path]', start_error_sec=0.0, end_error_sec=0.0, point_identity_hold=None)), chain_links=2, chain_segments=1)).store_args\ntests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py:195: AssertionError\nFAILED tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_identity_cli_keeps_canonical_attempts_and_frame_evidence\nFAILED tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_duplicate_point_combines_the_two_clips_at_the_shared_serve[shared_second]\nFAILED tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_duplicate_point_combines_the_two_clips_at_the_shared_serve[manual_first]\nFAILED tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\nFAILED tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_the_match_automatic_links\nFAILED tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py::test_store_is_idempotent_and_rejects_tampered_or_conflicting_gt\n============= 6 failed, 15 passed, 3 warnings in 67.81s (0:01:07) =============="
    },
    {
      "job_id": "20261207T225033Z_1e71e450ae85_scene-store-analytics-unit-and-pipeline-entry",
      "name": "scene-store-analytics-unit-and-pipeline-entry",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 0.098,
      "log": "[local path]",
      "log_excerpt": "local_jobs: resource admission failed: the pytest worker estimate exceeds the requested resources (memory_mib: 0 reserved + 9216 requested > 5500 limit)"
    }
  ]
}
