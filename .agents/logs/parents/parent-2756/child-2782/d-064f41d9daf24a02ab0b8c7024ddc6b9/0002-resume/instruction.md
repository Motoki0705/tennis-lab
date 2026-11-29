## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T004257Z_86a60f558a03_phase1-regression",
      "name": "phase1-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 341.701,
      "log": "[local path]",
      "log_excerpt": "E         json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)\nE        +  where 1 = CompletedProcess(args=['./.venv/bin/...\"Expecting value\", s, err.value) from None\\njson.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)[local path]').returncode\ntests/e2e/tasks/annotation/test_workflow.py:132: AssertionError\nE       AssertionError: deletions outside the canonical migration: {'src.tennis_scene.pipeline.orchestrator'}\ntests/e2e/development/test_architecture_boundaries.py:1739: AssertionError\n11.59s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]\n11.46s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\nFAILED tests/integration/tennis_scene/test_multiview_pose_store.py::test_republishing_legacy_candidates_preserves_the_pinned_identity\nFAILED tests/integration/tasks/annotation/test_scene_workflow.py::test_blank_cli_pins_policy_runs_isolated_condition_and_reports_without_publication\nFAILED tests/e2e/tasks/annotation/test_workflow.py::test_scene_entrypoint_annotates_continues_reloads_triangulates_and_publishes\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_removed_modules_have_no_forwarding_path_or_owned_reference\n================== 4 failed, 2489 passed in 335.57s (0:05:35) =================="
    },
    {
      "job_id": "20261129T004257Z_b72ad5239989_phase1-frozen-v4",
      "name": "phase1-frozen-v4",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 238.103,
      "log": "[local path]",
      "log_excerpt": "24f7a73a94d0\", \"v4_manifest_sha256\": \"8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c\", \"v4_sha256sums_sha256\": \"06a1ba201881cfe8cf873e721adc07d5367c0ae9e3893aaaf0570d098648eaae\"}, \"clip_count\": 69, \"checksum_verification\": {\"files_listed\": 21341, \"files_verified\": 829, \"scope\": \"ingest_files\"}, \"time_alignment\": {\"matched_clips\": 69, \"max_error_sec\": 0.0, \"tolerance_sec\": 1e-09}}"
    }
  ]
}
