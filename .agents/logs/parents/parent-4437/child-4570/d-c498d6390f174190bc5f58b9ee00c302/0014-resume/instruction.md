## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T040015Z_719b2c345066_i4570-prepush-9510b336a",
      "name": "i4570-prepush-9510b336a",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 283.019,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 374 passed in 276.96s (0:04:36) ========================\nPre-push pytest exited 0 in 282.52s"
    },
    {
      "job_id": "20261213T040015Z_a0eb7ddcb82a_i4570-regression-9510b336a",
      "name": "i4570-regression-9510b336a",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1174.401,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tasks/ball_detection/data/components/test_source_mix_sampler.py::test_invalid_weights_fail[-1]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_holdout_metrics.py::test_invalid_holdout_teacher_masks_fail_explicitly[mask0]\n0.00s teardown tests/unit/tasks/base/annotation/test_plan.py::test_unknown_fields_and_overallocated_resources_fail\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_holdout_metrics.py::test_invalid_holdout_teacher_masks_fail_explicitly[mask2]\n0.00s teardown tests/unit/tasks/ball_detection/data/components/test_source_mix_sampler.py::test_invalid_weights_fail[0]\n0.00s teardown tests/unit/tasks/ball_detection/data/components/test_source_mix_sampler.py::test_invalid_weights_fail[nan]\n0.00s teardown tests/unit/tasks/ball_detection/data/components/test_source_mix_sampler.py::test_invalid_weights_fail[inf]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[-1]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[0]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[nan]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_observed_nonfinite_target_fails\n0.00s teardown tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_invalid_metrics_values_are_errors_not_silent_defaults"
    },
    {
      "job_id": "20261213T040016Z_ced2854b16be_i4570-preview-cli-9510b336a",
      "name": "i4570-preview-cli-9510b336a",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 16.921,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise CalledProcessError(retcode, process.args,\nython', '-m', 'src.tasks.ball_detection.scripts.preview', '--kind', 'heatmaps', 'paths.project_root=[local path]', 'model.num_frames=2', 'data.image_size=[32,64]', 'data.heatmap_size=[32,64]', 'preview.sample_indices=[0]', 'preview.output_dir=heatmaps']' returned non-zero exit status 1."
    },
    {
      "job_id": "20261213T040016Z_d8a03dce51a3_i4570-counts-9510b336a",
      "name": "i4570-counts-9510b336a",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 96.383,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 25600 reserved + 4096 requested > 26741 limit)\nHEAD 9510b336ab1f3aea70e9a6f072452c21eda2775e\nverified tracknet ee2d0302ce35d0d844a3971976c0a2be8bed9f0edb50a02c19fea8d0da12d9d1\ntracknet (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) expected (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) 0.8\nverified meiji d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332\n3cam (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) expected (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) 11.0\n4cam (276, 184912, {'observed': 124268, 'interpolated': 6200, 'estimated': 48124, 'candidate_supported': 6320}) expected (276, 184912, {'observed': 124268, 'estimated': 48124, 'candidate_supported': 6320, 'interpolated': 6200}) 27.5\nverified web ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 42.7"
    },
    {
      "job_id": "20261213T040016Z_2e0131f7dfe3_i4570-contracts-9510b336a",
      "name": "i4570-contracts-9510b336a",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1148.252,
      "log": "[local path]",
      "log_excerpt": "0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.70s\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.72s"
    }
  ]
}
