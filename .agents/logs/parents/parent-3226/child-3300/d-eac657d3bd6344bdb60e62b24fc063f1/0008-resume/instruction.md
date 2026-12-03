## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T015219Z_d7002509257b_i3300-cpu-worker-regressions",
      "name": "i3300-cpu-worker-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 2013.289,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/utils/test_inference_recording.py::test_invalid_sampling_interval_fails_before_resources_start[nan]\n0.00s teardown tests/unit/utils/test_inference_recording.py::test_invalid_sampling_interval_fails_before_resources_start[-inf]\nFAILED tests/integration/tennis_scene/test_video_batch.py::test_single_entry_concurrent_export_cannot_mix_batch_publication[batch]\nFAILED tests/integration/tennis_scene/test_person_feature_runtime.py::test_partial_detection_cache_keeps_global_model_passes[1]\nFAILED tests/integration/tennis_scene/test_person_feature_runtime.py::test_partial_detection_cache_keeps_global_model_passes[2]\nFAILED tests/integration/tennis_scene/test_person_feature_runtime.py::test_split_features_keep_precision_identity_reuse_and_cache[fp32-float32]\nFAILED tests/integration/tennis_scene/test_person_feature_runtime.py::test_split_features_keep_precision_identity_reuse_and_cache[fp16-float16]\nFAILED tests/integration/tennis_scene/test_person_feature_adoption.py::test_override_crop_change_invalidates_cache_load_and_completion_marker[person_pose_features]\nFAILED tests/integration/tennis_scene/test_person_feature_adoption.py::test_override_crop_change_invalidates_cache_load_and_completion_marker[person_appearance_features]\nFAILED tests/integration/tennis_scene/test_person_feature_adoption.py::test_pose_precision_change_reuses_clip_and_appearance_target_needs_no_pose\nFAILED tests/integration/tennis_scene/test_inference_recording.py::test_multi_clip_executor_records_the_selected_clip_and_camera\n================== 9 failed, 232 passed in 929.76s (0:15:29) ==================="
    },
    {
      "job_id": "20261203T015305Z_d1938d2f49a7_i3300-production-declarations",
      "name": "i3300-production-declarations",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 9.487,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise RuntimeError(f\"Unexpected CPU thread configuration: {actual}\")\nRuntimeError: Unexpected CPU thread configuration: {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}"
    }
  ]
}
