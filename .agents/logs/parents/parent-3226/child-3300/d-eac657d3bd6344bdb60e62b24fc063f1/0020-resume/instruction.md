## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T070711Z_e15fdcde85bc_i3300-review-interrupt-recheck",
      "name": "i3300-review-interrupt-recheck",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 161.519,
      "log": "[local path]",
      "log_excerpt": "        assert interrupts == ([os.getpid()] if isinstance(failure, KeyboardInterrupt) else [])\n        assert receipt[\"status\"] == (\"interrupted\" if isinstance(failure, KeyboardInterrupt) else \"failed\")\n        assert sorted(attempts.values()) == [\"blocked\", \"failed\"]\n        failed_clip, = (clip for clip, status in attempts.items() if status == \"failed\")\nE        +  where False = all(<generator object test_interruption_and_device_failure_stop_without_partial_markers_then_resume.<locals>.<genexpr> at 0x7b67c9836e90>)\ntests/integration/tennis_scene/test_video_batch.py:375: AssertionError\n15.73s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]\n15.46s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\n6.23s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]\n0.01s setup    tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]\nFAILED tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]\n========================= 1 failed, 2 passed in 41.95s ========================="
    },
    {
      "job_id": "20261203T070711Z_7b806884be33_i3300-review-final-prepush",
      "name": "i3300-review-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 226.146,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 221.60s (0:03:41) ========================\nPre-push pytest exited 0 in 225.97s"
    }
  ]
}
