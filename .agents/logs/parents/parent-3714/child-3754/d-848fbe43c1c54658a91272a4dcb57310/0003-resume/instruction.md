## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T132517Z_74d1fcb5e96b_issue-3754-regression-retry",
      "name": "issue-3754-regression-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 174.671,
      "log": "[local path]",
      "log_excerpt": "21.52s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n18.45s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_geometry_reference_generation_persists_and_reads_s4_row_ids\n12.27s call     tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\n11.21s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt\n8.85s call     tests/integration/tasks/event_vlm/test_web_campaign.py::test_blind_review_is_retryable_and_publishes_with_pts\n8.73s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_rebuilt_auto_link_uses_public_analytics_pipeline\n8.32s call     tests/integration/tasks/event_vlm/test_web_campaign.py::test_stopped_publication_checks_saved_review_and_isolates_test\n7.33s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_degradation.py::test_eligibility_draw_and_both_methods_finish_before_reference_read\n7.23s call     tests/integration/tennis_scene/analytics/test_identity_postgres.py::test_hybrid_pins_detached_auto_links_for_native_annotated_release\n7.20s call     tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test\n=========== 1206 passed, 25 skipped, 9 warnings in 160.40s (0:02:40) ===========\nregression elapsed 164.88 s"
    },
    {
      "job_id": "20261207T132517Z_78d5029c932e_issue-3754-prepush-retry",
      "name": "issue-3754-prepush-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 298.569,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 291.41s (0:04:51) ========================\nPre-push pytest exited 0 in 298.36s"
    }
  ]
}
