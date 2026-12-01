## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T030251Z_b343e1da3365_issue-2788-review1-regression",
      "name": "issue-2788-review1-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 301.934,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_layout_is_required\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_nonpositive_overlay_width_is_rejected[0]\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_nonpositive_overlay_width_is_rejected[-1]\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_negative_start_frame_is_rejected_before_loading_data\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_invalid_overlay_settings_are_rejected[frame_stride-0]\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_invalid_overlay_settings_are_rejected[frame_stride--1]\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_invalid_overlay_settings_are_rejected[styles-value2]\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_invalid_overlay_settings_are_rejected[styles-value3]\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_invalid_overlay_settings_are_rejected[styles-value4]\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_source_speed_requires_overlay_layout\nFAILED tests/unit/tasks/ball_detection/visualization/test_orchestrator.py::test_runtime_config_rejects_unavailable_cuda_before_predictor_construction\n============ 15 failed, 767 passed, 1 warning in 292.68s (0:04:52) ============="
    }
  ]
}
