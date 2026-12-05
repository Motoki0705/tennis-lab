## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T131351Z_30c6baa28c01_issue-3609-major-analytics",
      "name": "issue-3609-major-analytics",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 96.142,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n8.74s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n8.33s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n6.91s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n5.57s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n4.86s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n4.67s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n4.22s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n3.39s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n3.09s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_detached_auto_links_for_native_annotated_release\n2.81s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_comparison_replay_and_statistics_ignore_replaced_scoring_references\n================== 727 passed, 8 warnings in 84.21s (0:01:24) =================="
    },
    {
      "job_id": "20261205T131351Z_2b5c39b3b687_issue-3609-major-prepush",
      "name": "issue-3609-major-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 305.583,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 74%]\n..................                                                       [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 79%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 440 passed in 300.35s (0:05:00) ========================\nPre-push pytest exited 0 in 305.42s"
    }
  ]
}
