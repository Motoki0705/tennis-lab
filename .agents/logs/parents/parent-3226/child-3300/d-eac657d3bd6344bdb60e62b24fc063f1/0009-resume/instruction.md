## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T022749Z_50295d83ab6b_i3300-production-declarations-v2",
      "name": "i3300-production-declarations-v2",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 175.737,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\nTypeError: NodeWork.__init__() missing 1 required positional argument: 'provenance'"
    },
    {
      "job_id": "20261203T022932Z_5552b30ba921_i3300-regression-recheck",
      "name": "i3300-regression-recheck",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 119.048,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_single_entry_concurrent_export_cannot_mix_batch_publication[single]\n0.00s setup    tests/integration/tennis_scene/test_inference_recording.py::test_multi_clip_executor_records_the_selected_clip_and_camera\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_single_entry_concurrent_export_cannot_mix_batch_publication[batch]\n0.00s teardown tests/integration/tennis_scene/test_person_feature_runtime.py::test_partial_detection_cache_keeps_global_model_passes[2]\n0.00s teardown tests/integration/tennis_scene/test_person_feature_adoption.py::test_override_crop_change_invalidates_cache_load_and_completion_marker[person_appearance_features]\n0.00s teardown tests/integration/tennis_scene/test_person_feature_runtime.py::test_split_features_keep_precision_identity_reuse_and_cache[fp16-float16]\n0.00s teardown tests/integration/tennis_scene/test_person_feature_adoption.py::test_override_crop_change_invalidates_cache_load_and_completion_marker[person_pose_features]\n0.00s teardown tests/integration/tennis_scene/test_person_feature_runtime.py::test_split_features_keep_precision_identity_reuse_and_cache[fp32-float32]\n0.00s teardown tests/integration/tennis_scene/test_person_feature_adoption.py::test_pose_precision_change_reuses_clip_and_appearance_target_needs_no_pose\n0.00s teardown tests/integration/tennis_scene/test_person_feature_runtime.py::test_partial_detection_cache_keeps_global_model_passes[1]\n0.00s teardown tests/integration/tennis_scene/test_inference_recording.py::test_multi_clip_executor_records_the_selected_clip_and_camera\n======================== 10 passed in 114.16s (0:01:54) ========================"
    }
  ]
}
