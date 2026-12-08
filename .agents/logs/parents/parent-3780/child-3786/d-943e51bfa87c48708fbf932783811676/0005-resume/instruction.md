## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T110307Z_28d9c88729be_i3786-court-seeds-prepush",
      "name": "i3786-court-seeds-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 243.059,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 238.25s (0:03:58) ========================\nPre-push pytest exited 0 in 242.75s"
    },
    {
      "job_id": "20261208T110307Z_6023e2d19303_i3786-court-seeds-regression",
      "name": "i3786-court-seeds-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 56.274,
      "log": "[local path]",
      "log_excerpt": "created: 3/3 workers\n3 workers [102 items]\n\n........................................................................ [ 70%]\n..............................                                           [100%]\n============================= slowest 5 durations ==============================\n16.73s call     tests/integration/tennis_scene/test_video_court.py::test_single_entry_and_multi_clip_plan_use_identical_shared_court_without_checkpoint[False]\n15.12s call     tests/integration/tennis_scene/test_video_court.py::test_single_entry_and_multi_clip_plan_use_identical_shared_court_without_checkpoint[True]\n3.57s call     tests/integration/tennis_scene/test_video_court.py::test_separate_drift_changes_consumers_and_marker_without_mutating_shared_h\n3.17s call     tests/integration/tennis_scene/test_video_court.py::test_policy_change_invalidates_court_descendants_but_reuses_independent_roots\n2.89s call     tests/integration/tennis_scene/test_match_pipeline.py::test_match_command_resumes_from_raw_edits_and_creates_inventory\n============================= 102 passed in 52.68s ============================="
    }
  ]
}
