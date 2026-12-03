## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T031626Z_94907ccda197_pr3219-selfcheck-ci-retry",
      "name": "pr3219-selfcheck-ci-retry",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 10409.758,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/integration/tasks/annotation/test_automatic_continuation.py::test_three_camera_workflow_continues_saved_timeout_without_restarting_completed_cameras\nFAILED tests/integration/tasks/base/test_dataset_samples_config.py::test_sample_config_rejects_non_camera_rendering[blcs]\nFAILED tests/integration/tasks/blcs/test_generation_config.py::test_generation_default_uses_canonical_single_object_path\nFAILED tests/integration/tasks/blcs/test_generation_config.py::test_generation_composes_explicit_court_keypoint_selector[physical_v1-physical_courtkp20_v1]\nFAILED tests/integration/tasks/blcs/test_generation_config.py::test_single_object_generation_has_explicit_bounded_physics_budget\nFAILED tests/integration/tasks/blcs/test_visualize_config.py::test_default_config_parses_style_and_view\nFAILED tests/integration/tasks/blcs/test_visualize_config.py::test_multiview_config_uses_canonical_single_object_scene\nFAILED tests/integration/tasks/blcs/test_visualize_config.py::test_style_and_view_hydra_overrides\nFAILED tests/integration/tasks/blcs/test_visualize_config.py::test_style_rejects_wrong_exact_type\nFAILED tests/integration/tasks/test_single_object_axial_runtime.py::test_axial_checkpoint_roundtrip_preserves_predictions[blcs]\nFAILED tests/integration/tasks/test_single_object_axial_runtime.py::test_gan_keeps_a_trainable_discriminator[blcs]\n== 76 failed, 20372 passed, 109 skipped, 2322 warnings in 6829.09s (1:53:49) ==="
    }
  ]
}
