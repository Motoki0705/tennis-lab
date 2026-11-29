## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T031646Z_896bcd05f732_issue-2785-regression",
      "name": "issue-2785-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 524.627,
      "log": "[local path]",
      "log_excerpt": "15.49s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]\n15.48s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\n14.37s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[dataset]\n13.54s call     tests/e2e/tennis_scene/test_video_batch_cli.py::test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure[False]\n13.08s call     tests/e2e/tennis_scene/test_video_batch_cli.py::test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure[True]\n12.58s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True]"
    }
  ]
}
