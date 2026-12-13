## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T042515Z_d20258f0f3ea_i4570-prepush-51ab99807",
      "name": "i4570-prepush-51ab99807",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 267.347,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 374 passed in 262.58s (0:04:22) ========================\nPre-push pytest exited 0 in 267.17s"
    },
    {
      "job_id": "20261213T042515Z_273d04a94493_i4570-regression-51ab99807",
      "name": "i4570-regression-51ab99807",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 855.974,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_invalid_metrics_values_are_errors_not_silent_defaults\n0.00s teardown tests/unit/tasks/ball_detection/data/components/test_source_mix_sampler.py::test_invalid_weights_fail[0]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_holdout_metrics.py::test_large_errors_and_misses_remain_visible\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_holdout_metrics.py::test_invalid_holdout_teacher_masks_fail_explicitly[mask3]\n0.00s teardown tests/unit/tasks/ball_detection/model_io/test_adapters.py::test_training_heatmap_range_fails_before_forward[1.01]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[0]\n0.00s teardown tests/unit/tasks/ball_detection/models/mdd/test_x3d_csn.py::test_incompatible_encoder_settings_fail[changes1]\n0.00s teardown tests/unit/tasks/annotation/test_reporting.py::test_compact_status_preserves_publication_and_counts_failures\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_candidate_recall.py::test_invalid_radius_fails[inf]\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_temporal_heatmap_metrics.py::test_location_errors_are_not_gated_and_empty_support_is_null\n0.00s teardown tests/unit/tasks/ball_detection/evaluation/test_temporal_metrics.py::test_location_metrics_need_no_presence_scores_and_count_only_observed_errors\n0.00s teardown tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_non_finite_metrics_values_are_errors"
    },
    {
      "job_id": "20261213T042515Z_01b3ff48c9bd_i4570-preview-cli-51ab99807",
      "name": "i4570-preview-cli-51ab99807",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 37.994,
      "log": "[local path]",
      "log_excerpt": "HEAD 51ab998073c351e459ce83bba09c4c6b1a9ffc84\nSaved 1 ball heatmap preview(s) to [local path] log directory [local path] (62, 368, 3) 77a32ff2c25e421c92417dc50daa09cccb545a127c79cb2210fd8dbebceb00e8\nSaved 1 augmentation preview(s) to [local path] log directory [local path] (142, 140, 3) 77a32ff2c25e421c92417dc50daa09cccb545a127c79cb2210fd8dbebceb00e8\nRejected log outside the configured output root before writing\nRejected alias before creating a Hydra log"
    },
    {
      "job_id": "20261213T042516Z_2a3c7cfcfbe2_i4570-counts-51ab99807",
      "name": "i4570-counts-51ab99807",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 123.074,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit, memory_mib: 23552 reserved + 4096 requested > 26741 limit)\nHEAD 51ab998073c351e459ce83bba09c4c6b1a9ffc84\nverified tracknet ee2d0302ce35d0d844a3971976c0a2be8bed9f0edb50a02c19fea8d0da12d9d1\ntracknet (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) expected (95, 19835, {'observed': 19024, 'occlusion_estimated': 82}) 1.0\nverified meiji d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332\n3cam (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) expected (171, 88872, {'observed': 73684, 'interpolated': 1163, 'occlusion_estimated': 412, 'unresolved': 13613}) 10.7\n4cam (276, 184912, {'observed': 124268, 'interpolated': 6200, 'estimated': 48124, 'candidate_supported': 6320}) expected (276, 184912, {'observed': 124268, 'estimated': 48124, 'candidate_supported': 6320, 'interpolated': 6200}) 26.5\nverified web ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\nweb (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) expected (1534, 957242, {'observed': 647934, 'interpolated': 13016, 'occlusion_estimated': 1387, 'unresolved': 37358, 'out_of_frame': 22962}) 49.6"
    },
    {
      "job_id": "20261213T042516Z_63a2371e91eb_i4570-contracts-51ab99807",
      "name": "i4570-contracts-51ab99807",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 363.893,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/utils/configuration/test_paths.py::test_reserved_prefix_error_names_why_the_prefix_is_reserved[external_asset/work-the name of the external_asset path role]\n0.00s teardown tests/unit/utils/configuration/test_paths.py::test_reserved_prefix_error_names_why_the_prefix_is_reserved[outputs/legacy-a legacy root directory name]\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.50s\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.83s"
    }
  ]
}
