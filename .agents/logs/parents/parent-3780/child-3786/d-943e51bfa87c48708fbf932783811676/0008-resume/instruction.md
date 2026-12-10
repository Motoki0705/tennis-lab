## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T235403Z_307652aaa9cc_i3786-match-publication-prepush",
      "name": "i3786-match-publication-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 242.242,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 237.44s (0:03:57) ========================\nPre-push pytest exited 0 in 241.99s"
    },
    {
      "job_id": "20261208T235403Z_24b73252b607_i3786-shared-court-spawn",
      "name": "i3786-shared-court-spawn",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 440.321,
      "log": "[local path]",
      "log_excerpt": "INFO Shared court cam1: common reasons=(), clips={'ok': 2, 'failed': 1}\nINFO Shared court cam2: common reasons=(), clips={'failed': 3}\nINFO Shared court cam3: common reasons=(), clips={'failed': 3}\naccepted\", \"frames\": [41, 124, 289, 331, 372], \"max_measured_displacement_px\": 1.2382505268769197, \"measurement\": \"failed\", \"reason\": \"drift_unobservable\", \"status\": \"warning\"}, \"cam3\": {\"common\": \"accepted\", \"frames\": [41, 124, 289, 331, 372], \"max_measured_displacement_px\": 6.326345945246876, \"measurement\": \"warning\", \"reason\": \"camera_moved_possible\", \"status\": \"warning\"}}}, \"status\": \"passed\"}"
    },
    {
      "job_id": "20261208T235403Z_8a23947df96d_i3786-match-publication-regressions",
      "name": "i3786-match-publication-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 166.548,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncreated: 3/3 workers\n3 workers [56 items]\n\n........................................................                 [100%]\n============================= slowest 5 durations ==============================\n70.31s call     tests/integration/tennis_scene/test_video_court.py::test_single_entry_and_multi_clip_plan_use_identical_shared_court_without_checkpoint[True]\n70.17s call     tests/integration/tennis_scene/test_video_court.py::test_single_entry_and_multi_clip_plan_use_identical_shared_court_without_checkpoint[False]\n38.17s call     tests/integration/tennis_scene/test_match_pipeline.py::test_match_command_resumes_from_raw_edits_and_creates_inventory\n32.45s call     tests/integration/tennis_scene/test_video_court.py::test_separate_drift_changes_consumers_and_marker_without_mutating_shared_h\n31.57s call     tests/integration/tennis_scene/test_video_court.py::test_policy_change_invalidates_court_descendants_but_reuses_independent_roots\n======================== 56 passed in 163.32s (0:02:43) ========================"
    }
  ]
}
