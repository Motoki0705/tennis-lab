## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T211146Z_7d9342ac1346_i4570-prepush-54d103d6e",
      "name": "i4570-prepush-54d103d6e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 427.599,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 419.76s (0:06:59) ========================\nPre-push pytest exited 0 in 427.28s"
    },
    {
      "job_id": "20261212T211147Z_bf298a3db33e_i4570-regression-54d103d6e",
      "name": "i4570-regression-54d103d6e",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1187.656,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/integration/tasks/ball_detection/test_all_frame_windows.py::test_distribution_annotation_failures_never_remove_negative_supervision_silently[notes]\n0.00s teardown tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_invalid_metrics_values_are_errors_not_silent_defaults\n0.00s teardown tests/unit/tasks/ball_detection/annotation/test_inference.py::test_short_clip_fails_without_model_or_padding\n0.00s call     tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[81-26-0-failed]\n0.00s teardown tests/unit/tasks/ball_detection/visualization/test_overlay.py::test_nonpositive_render_width_fails_before_opening_store\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[pose_jump_primary-nan]\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[strides-value0]\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[scope_stride-2]\n0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[grid_x-0]\n0.00s teardown tests/unit/tasks/annotation/test_reporting.py::test_compact_status_preserves_publication_and_counts_failures\nFAILED tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_status_filter_and_raw_api_use_stable_clip_id\n============ 1 failed, 1257 passed, 2 skipped in 1178.11s (0:19:38) ============"
    },
    {
      "job_id": "20261212T211147Z_f5fa6263277f_i4570-contracts-54d103d6e",
      "name": "i4570-contracts-54d103d6e",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 485.714,
      "log": "[local path]",
      "log_excerpt": "0.01s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n==================================== ERRORS ====================================\n_ ERROR collecting tests/unit/tasks/ball_detection/annotation/test_video_publication.py _\nERROR tests/unit/tasks/ball_detection/annotation/test_video_publication.py\n!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!\n878 tests collected, 1 error in 6.72s\nTraceback (most recent call last):\n    raise RuntimeError(f\"{ref} collection exit {status}\")\nRuntimeError: 00f77c889a55f9363db5b1227d7d173d9ae47872 collection exit 2"
    },
    {
      "job_id": "20261212T211147Z_c0736ed1b66d_i4570-counts-54d103d6e",
      "name": "i4570-counts-54d103d6e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 103.009,
      "log": "[local path]",
      "log_excerpt": "HEAD 54d103d6e5034c2706ca177a6b68bee20b4a1e39\ntracknet (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) expected (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) 1.3\n3cam (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) expected (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) 11.6\n4cam (276, 184912, {'observed': 124268, 'interpolated': 6200, 'estimated': 48124, 'candidate_supported': 6320}) expected (276, 184912, {'observed': 124268, 'estimated': 48124, 'candidate_supported': 6320, 'interpolated': 6200}) 33.7\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 63.8"
    }
  ]
}
