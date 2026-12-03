## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T171238Z_2b984ea57293_i3451-video-batch",
      "name": "i3451-video-batch",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1754.522,
      "log": "[local path]",
      "log_excerpt": "0.00s setup    tests/integration/tennis_scene/test_video_batch.py::test_clip_failure_keeps_the_resident_model_for_other_clips[VideoReadError]\n0.00s setup    tests/integration/tennis_scene/test_video_batch.py::test_clip_failure_keeps_the_resident_model_for_other_clips[ValueError]\n0.00s setup    tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]\n0.00s setup    tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\n0.00s setup    tests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error[default]\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error[default]\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_clip_failure_keeps_the_resident_model_for_other_clips[ValueError]\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_clip_failure_keeps_the_resident_model_for_other_clips[VideoReadError]\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_shared_model_load_failure_is_fatal_even_when_it_is_a_value_error[reversed]\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\n0.00s teardown tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]"
    },
    {
      "job_id": "20261203T171238Z_af65ea00db35_i3451-prepush",
      "name": "i3451-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1299.253,
      "log": "[local path]",
      "log_excerpt": "skip shared-memory-ci-scope (no matching change)\n============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 4 items\n\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n============================== 4 passed in 59.99s ==============================\nPre-push pytest exited 0 in 62.65s"
    }
  ]
}
