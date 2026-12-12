## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T230525Z_ffead33d481f_i4570-prepush-5cea24975",
      "name": "i4570-prepush-5cea24975",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 406.902,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 398.97s (0:06:38) ========================\nPre-push pytest exited 0 in 406.63s"
    },
    {
      "job_id": "20261212T230525Z_460cd7f6e939_i4570-regression-5cea24975",
      "name": "i4570-regression-5cea24975",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 984.018,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/integration/tasks/ball_detection/test_all_frame_windows.py::test_corrupt_or_unpublished_all_frame_manifests_fail_before_images[owner]\n0.00s teardown tests/integration/tasks/ball_detection/test_all_frame_windows.py::test_corrupt_or_unpublished_all_frame_manifests_fail_before_images[pack]\n0.00s teardown tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[81-25-1-failed]\n0.00s teardown tests/integration/tasks/ball_detection/test_all_frame_windows.py::test_corrupt_or_unpublished_all_frame_manifests_fail_before_images[kind]\n0.00s teardown tests/integration/tasks/ball_detection/test_all_frame_windows.py::test_corrupt_or_unpublished_all_frame_manifests_fail_before_images[interval]\n0.00s teardown tests/unit/tasks/ball_detection/visualization/review/test_checkpoints.py::test_non_finite_metrics_values_are_errors\n0.00s teardown tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[82-25-0-failed]\n0.00s teardown tests/unit/tasks/base/annotation/test_plan.py::test_unknown_fields_and_overallocated_resources_fail\n0.00s teardown tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[81-26-0-failed]\n0.00s call     tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[81-25-1-failed]\n0.00s call     tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[82-25-0-failed]\n0.00s call     tests/unit/tennis_scene/evaluation/test_annotation_acceptance.py::test_clip000_thresholds_apply_to_all_cameras_together[81-26-0-failed]"
    },
    {
      "job_id": "20261212T230525Z_b2882be82b9d_i4570-contracts-5cea24975",
      "name": "i4570-contracts-5cea24975",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 544.792,
      "log": "[local path]",
      "log_excerpt": "0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n0.00s setup    tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-separate-roots]\n0.00s teardown tests/unit/utils/test_output_layout.py::test_all_task_cli_output_contracts[plcs.scripts.analysis.visualize_rotation_error_samples-defaults]\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.66s\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 4.75s"
    }
  ]
}
