## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T122739Z_8623c1b34a6f_issue-3579-final-analytics",
      "name": "issue-3579-final-analytics",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 90.694,
      "log": "[local path]",
      "log_excerpt": ".......                                                                  [100%]\n---- generated xml file: [local path] -----\n============================= slowest 8 durations ==============================\n9.08s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n8.33s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n5.50s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n5.14s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n4.86s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n4.48s call     tests/unit/tennis_scene/analytics/outcome_gt/test_auto_boundary.py::test_auto_entries_exist_and_never_import_the_outcome_gt\n3.12s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export\n3.05s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_detached_auto_links_for_native_annotated_release\n================== 727 passed, 8 warnings in 84.45s (0:01:24) =================="
    },
    {
      "job_id": "20261205T122739Z_fe54f0f9de23_issue-3579-archive-consumers",
      "name": "issue-3579-archive-consumers",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 214.771,
      "log": "[local path]",
      "log_excerpt": "10.95s call     tests/integration/tennis_scene/test_cpu_workers.py::test_failed_export_does_not_repeat_while_another_clip_completes[adopt]\n9.87s call     tests/integration/tennis_scene/test_cpu_workers.py::test_failed_export_does_not_repeat_while_another_clip_completes[submit]\n8.53s call     tests/integration/tennis_scene/test_cpu_workers.py::test_fatal_worker_failure_withdraws_private_files[exit-process .* terminated abruptly]"
    },
    {
      "job_id": "20261205T122739Z_d2875c1b62d2_issue-3579-final-prepush",
      "name": "issue-3579-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 311.311,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 74%]\n..................                                                       [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 79%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 440 passed in 306.01s (0:05:06) ========================\nPre-push pytest exited 0 in 311.12s"
    }
  ]
}
