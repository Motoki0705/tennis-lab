## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T005810Z_94bdb4b94e7d_i4570-prepush-74d32a8cf",
      "name": "i4570-prepush-74d32a8cf",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 10274.079,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n================== 1 failed, 373 passed in 288.47s (0:04:48) ==================="
    },
    {
      "job_id": "20261213T005811Z_82acc8b05ad8_i4570-regression-74d32a8cf",
      "name": "i4570-regression-74d32a8cf",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 10622.222,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tasks/ball_detection/models/mdd/test_x3d_csn.py::test_incompatible_encoder_settings_fail[changes1]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_holdout_metrics.py::test_invalid_holdout_teacher_masks_fail_explicitly[mask3]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[inf]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_holdout_metrics.py::test_invalid_holdout_teacher_masks_fail_explicitly[mask1]\n0.00s teardown tests/unit/tasks/ball_detection/model_io/test_normalization.py::test_missing_or_invalid_saved_normalization_is_an_error[block1]\n0.00s teardown tests/unit/tasks/ball_detection/model_io/test_normalization.py::test_missing_or_invalid_saved_normalization_is_an_error[block4]\n0.00s teardown tests/unit/tasks/ball_detection/model_io/test_normalization.py::test_missing_or_invalid_saved_normalization_is_an_error[block3]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[-1]\n0.00s teardown tests/unit/tasks/ball_detection/model_io/test_normalization.py::test_missing_or_invalid_saved_normalization_is_an_error[block0]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_observed_nonfinite_target_fails\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[nan]\n0.00s teardown tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_non_finite_metrics_values_are_errors"
    },
    {
      "job_id": "20261213T005811Z_e2859ed693b6_i4570-counts-74d32a8cf",
      "name": "i4570-counts-74d32a8cf",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 9874.876,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 4096 requested > 26741 limit)\nHEAD 74d32a8cf53b12645036e1e2e511b441d73dce26\nverified tracknet ee2d0302ce35d0d844a3971976c0a2be8bed9f0edb50a02c19fea8d0da12d9d1\ntracknet (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) expected (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) 0.6\nverified meiji d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332\n3cam (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) expected (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) 8.6\n4cam (276, 184912, {'observed': 124268, 'interpolated': 6200, 'estimated': 48124, 'candidate_supported': 6320}) expected (276, 184912, {'observed': 124268, 'estimated': 48124, 'candidate_supported': 6320, 'interpolated': 6200}) 24.7\nverified web ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 41.4"
    },
    {
      "job_id": "20261213T005811Z_c5ce8b123a6e_i4570-contracts-74d32a8cf",
      "name": "i4570-contracts-74d32a8cf",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 9979.075,
      "log": "[local path]",
      "log_excerpt": "0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.54s\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.74s"
    },
    {
      "job_id": "20261213T005811Z_43526149293d_i4570-preview-cli-74d32a8cf",
      "name": "i4570-preview-cli-74d32a8cf",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 9799.71,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nHEAD 74d32a8cf53b12645036e1e2e511b441d73dce26\nSaved 1 ball heatmap preview(s) to [local path] (62, 368, 3) 77a32ff2c25e421c92417dc50daa09cccb545a127c79cb2210fd8dbebceb00e8\nSaved 1 augmentation preview(s) to [local path] (142, 140, 3) 77a32ff2c25e421c92417dc50daa09cccb545a127c79cb2210fd8dbebceb00e8\nRejected alias before creating a Hydra log"
    }
  ]
}
