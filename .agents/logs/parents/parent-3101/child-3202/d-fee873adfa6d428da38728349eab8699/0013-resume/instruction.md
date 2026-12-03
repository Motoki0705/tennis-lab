## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T110826Z_c7b6916d4179_pr3219-major-ci-cpu-retry",
      "name": "pr3219-major-ci-cpu-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 6819.601,
      "log": "[local path]",
      "log_excerpt": "SKIPPED [1] tests/integration/synthetic_data_generation/test_appearance_import.py:18: Set NHT_SOURCE_WORKSPACE to run the real-data CPU import test\nSKIPPED [1] tests/unit/tasks/base/visualization/review/test_camera.py:35: BLCS sample scene is unavailable\nSKIPPED [1] tests/unit/tasks/base/visualization/review/test_camera.py:48: BLCS sample scene is unavailable\nSKIPPED [1] tests/unit/tasks/base/visualization/review/test_camera.py:61: BLCS sample scene is unavailable\nSKIPPED [5] tests/unit/tasks/base/visualization/review/test_camera.py:72: BLCS sample scene is unavailable\nSKIPPED [1] tests/unit/tasks/court_detection/geometry/test_pose.py:320: CUDA bf16 is required for the Lightning runtime regression.\nSKIPPED [1] tests/integration/tasks/ball_detection/test_multiscale_query.py:39: Requires CUDA and an explicitly built official MSDA binary\nSKIPPED [1] tests/integration/tasks/ball_detection/test_multiscale_query.py:63: Requires CUDA and an explicitly built official MSDA binary\nSKIPPED [2] tests/integration/tasks/ball_detection/test_multiscale_query.py:80: Requires CUDA and an explicitly built official MSDA binary\nSKIPPED [1] tests/integration/tasks/ball_detection/test_multiscale_query.py:116: Requires CUDA and an explicitly built official MSDA binary\n======== 27950 passed, 109 skipped, 2347 warnings in 6609.95s (1:50:09) ========\nCI-equivalent pytest elapsed=6629.32 exit=0"
    },
    {
      "job_id": "20261202T110826Z_d5604fdbc2f9_pr3219-major-ci-support-retry",
      "name": "pr3219-major-ci-support-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 185.902,
      "log": "[local path]",
      "log_excerpt": "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\ntest result: ok. 4 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\ntest result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.84s\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s"
    }
  ]
}
