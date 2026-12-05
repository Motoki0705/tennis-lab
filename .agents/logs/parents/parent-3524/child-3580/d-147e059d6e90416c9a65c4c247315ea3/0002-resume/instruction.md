## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T104325Z_cbadd8b8ccba_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 297.078,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 74%]\n..................                                                       [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 79%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 440 passed in 290.72s (0:04:50) ========================\nPre-push pytest exited 0 in 296.89s"
    },
    {
      "job_id": "20261205T104326Z_227899789a86_postgres-3580",
      "name": "postgres-3580",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 142.956,
      "log": "[local path]",
      "log_excerpt": "2.74s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n2.72s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n2.63s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_stale_auto_generation\n========== 75 passed, 28 deselected, 8 warnings in 121.54s (0:02:01) ===========\n Container tl-3580-ynoxrcot-postgres-1 Stopping \n Container tl-3580-ynoxrcot-postgres-1 Stopped \n Container tl-3580-ynoxrcot-postgres-1 Removing \n Container tl-3580-ynoxrcot-postgres-1 Removed \n Volume tl-3580-ynoxrcot_analytics-postgres-data Removing \n Network tl-3580-ynoxrcot_default Removing \n Volume tl-3580-ynoxrcot_analytics-postgres-data Removed \n Network tl-3580-ynoxrcot_default Removed "
    },
    {
      "job_id": "20261205T104326Z_41ea99521511_multiview-store-3580",
      "name": "multiview-store-3580",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 71.194,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [100%]\n\n============================= slowest 8 durations ==============================\n3.37s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_empty_observations_require_enabled_person_inputs[dino-disabled]\n3.32s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_legacy_dependencies_are_rejected_at_each_input_level[player_association-person_identities-person_detection/cam0]\n3.26s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_empty_observations_require_enabled_person_inputs[vitpose-disabled]\n3.20s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_legacy_dependencies_are_rejected_at_each_input_level[camera_alignment-aligned_cameras-court_detection/cam0]\n2.40s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_saved_inputs_reject_mixed_people_settings_across_cameras[threshold]\n2.13s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_tracking_cli_pins_candidates_and_preserves_their_source_timeline\n2.06s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_output_publication_rejects_an_existing_store_with_other_components\n2.05s setup    tests/integration/tennis_scene/test_multiview_pose_store.py::test_empty_observations_require_enabled_person_inputs[enabled-empty]\n======================== 30 passed in 65.76s (0:01:05) ========================="
    }
  ]
}
