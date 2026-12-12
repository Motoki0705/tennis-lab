## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T221037Z_c7ead5a1999e_i4570-prepush-0537776b1",
      "name": "i4570-prepush-0537776b1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 390.831,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 383.06s (0:06:23) ========================\nPre-push pytest exited 0 in 390.57s"
    },
    {
      "job_id": "20261212T221038Z_f63ae9aa3458_i4570-regression-0537776b1",
      "name": "i4570-regression-0537776b1",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1146.441,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[81-26-0-failed]\n0.00s teardown tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[82-25-0-failed]\n0.00s call     tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_invalid_metrics_values_are_errors_not_silent_defaults\n0.00s teardown tests/unit/tasks/annotation/test_reporting.py::test_compact_status_preserves_publication_and_counts_failures\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[strides-value0]\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[strides-value1]\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[scope_stride-2]\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[grid_x-0]\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[pose_jump_primary-nan]\n0.00s teardown tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_invalid_metrics_values_are_errors_not_silent_defaults\nFAILED tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_status_filter_and_raw_api_use_stable_clip_id\n============ 1 failed, 1283 passed, 2 skipped in 1136.92s (0:18:56) ============"
    },
    {
      "job_id": "20261212T221038Z_c2365b7b5b0f_i4570-contracts-0537776b1",
      "name": "i4570-contracts-0537776b1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 527.625,
      "log": "[local path]",
      "log_excerpt": "0.01s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.74s\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 4.85s"
    },
    {
      "job_id": "20261212T221038Z_4b0b9aa7ced0_i4570-counts-0537776b1",
      "name": "i4570-counts-0537776b1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 135.092,
      "log": "[local path]",
      "log_excerpt": "HEAD 0537776b144f2773183e01834806043a420ab026\ntracknet (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) expected (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) 1.6\n3cam (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) expected (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) 20.3\n4cam (276, 184912, {'observed': 124268, 'interpolated': 6200, 'estimated': 48124, 'candidate_supported': 6320}) expected (276, 184912, {'observed': 124268, 'estimated': 48124, 'candidate_supported': 6320, 'interpolated': 6200}) 55.0\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 73.6"
    },
    {
      "job_id": "20261212T221039Z_01fa82234df1_i4570-collections-54d103d6e",
      "name": "i4570-collections-54d103d6e",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 263.168,
      "log": "[local path]",
      "log_excerpt": "pr non-shard jobs {'Check record-only paths': 'success', 'Lint': 'success', 'CPU lane plan': 'success', 'PostgreSQL analytics integration tests': 'failure'}\npr shards 11 results 27521 counts {'passed': 27196, 'failed': 210, 'skipped': 115} issues []\nmain 49029288618 c18f7448638b95400adfeae42dedfba7da1c7c2f failure 1\nmain collection failures 8 across shards {11: 8}\nmain PostgreSQL failure ['tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows']\nmain non-shard jobs {'Check record-only paths': 'success', 'PostgreSQL analytics integration tests': 'failure', 'Lint': 'success', 'CPU lane plan': 'success'}\nmain shards 11 results 27521 counts {'passed': 27197, 'failed': 209, 'skipped': 115} issues []\nNew collection failures [] main only ['tests/unit/tasks/event_vlm/serving/test_generation.py', 'tests/unit/tasks/event_vlm/serving/test_ui_comparison.py', 'tests/unit/tasks/event_vlm/serving/test_video_chat.py'] new PostgreSQL []\nPR failures 210 main failures 209 common 208 PR only 2 main only 1 new job failures {}\nPR-only failure tests/unit/tasks/ball_detection/data/test_teacher_masks.py::test_masks_preserve_review_facts_and_limit_both_teacher_heads main passed\nPR-only failure tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_status_filter_and_raw_api_use_stable_clip_id main passed\nmain-only failure src/tennis_web/tests/test_statistics_copy.py::test_every_known_statistics_reason_has_japanese_copy PR passed"
    }
  ]
}
