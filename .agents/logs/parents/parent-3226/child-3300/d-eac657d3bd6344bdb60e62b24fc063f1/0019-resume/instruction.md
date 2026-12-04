## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T065709Z_e9b9907b6dce_i3300-review-regressions",
      "name": "i3300-review-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 460.095,
      "log": "[local path]",
      "log_excerpt": "                execute(pipeline, dataset, continue_on_error=continue_on_error)\n        assert interrupts == ([os.getpid()] if isinstance(failure, KeyboardInterrupt) else [])\n        assert receipt[\"status\"] == (\"interrupted\" if isinstance(failure, KeyboardInterrupt) else \"failed\")\n>       assert receipt[\"nodes\"][\"video_000/clip_000\"][\"ball_detection/cam1\"][\"status\"] == \"failed\"\nE       AssertionError: assert 'blocked' == 'failed'\nE         - failed\ntests/integration/tennis_scene/test_video_batch.py:371: AssertionError\n21.84s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]\n16.74s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]\n9.71s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\nFAILED tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\n=================== 1 failed, 66 passed in 213.41s (0:03:33) ==================="
    },
    {
      "job_id": "20261203T065709Z_4f1a8a792da1_i3300-review-prepush",
      "name": "i3300-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 242.082,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 237.24s (0:03:57) ========================\nPre-push pytest exited 0 in 241.86s"
    },
    {
      "job_id": "20261203T065940Z_cdebe57fb68c_i3300-review-prepare-c1",
      "name": "i3300-review-prepare-c1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 20.858,
      "log": "[local path]",
      "log_excerpt": "Verified fresh standard input and the frozen multiview input for video_000/clip_027\nVerified fresh standard input and the frozen multiview input for video_000/clip_037\nExclusive GPU estimate: 3396.76 seconds"
    }
  ]
}
