## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T005510Z_0a193e330f7f_phase1-regression-native",
      "name": "phase1-regression-native",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 348.012,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\ncamera_id\": \"far\", \"state\": \"ready\", \"reason\": null, \"current_attempt\": null, \"revision\": null, \"completion\": null, \"summary\": {\"total\": 4, \"processed\": 0, \"unprocessed\": 4, \"final_unknown\": 0, \"complete\": false}, \"processed_before\": 0, \"processed_after\": 0, \"new_processed\": [], \"worker_state\": \"ready\"}], \"failures\": [], \"reason\": \"annotating or continuing unprocessed camera frames\", \"stages\": []}\nE         Traceback (most recent call last):\nE             raise JSONDecodeError(\"Expecting value\", s, err.value) from None\nE         json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)\nE        +  where 1 = CompletedProcess(args=['[local path]', '-c', '[local path]').returncode\ntests/e2e/tasks/annotation/test_workflow.py:132: AssertionError\n11.74s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\nFAILED tests/e2e/tasks/annotation/test_workflow.py::test_scene_entrypoint_annotates_continues_reloads_triangulates_and_publishes\n================== 1 failed, 2492 passed in 342.70s (0:05:42) =================="
    }
  ]
}
