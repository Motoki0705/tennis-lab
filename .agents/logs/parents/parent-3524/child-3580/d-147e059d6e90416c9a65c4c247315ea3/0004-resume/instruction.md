## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T123853Z_37538be76ac8_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 312.844,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 74%]\n..................                                                       [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 79%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 440 passed in 306.38s (0:05:06) ========================\nPre-push pytest exited 0 in 312.67s"
    },
    {
      "job_id": "20261205T123854Z_98ed7c5ccb7d_postgres-3580-review",
      "name": "postgres-3580-review",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 144.091,
      "log": "[local path]",
      "log_excerpt": "2.97s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_observed_rule_point_conflict_interrupts_auto_score_ledger\n2.78s call     src/tennis_web/tests/test_read_api.py::test_read_api_rejects_stale_auto_generation\n2.71s call     tests/integration/tennis_scene/analytics/test_auto_postgres.py::test_detector_window_release_uses_observed_boundaries_and_scene_v2\n========== 75 passed, 28 deselected, 8 warnings in 123.07s (0:02:03) ===========\n Container tl-3580-review-51edc8-postgres-1 Stopping \n Container tl-3580-review-51edc8-postgres-1 Stopped \n Container tl-3580-review-51edc8-postgres-1 Removing \n Container tl-3580-review-51edc8-postgres-1 Removed \n Volume tl-3580-review-51edc8_analytics-postgres-data Removing \n Network tl-3580-review-51edc8_default Removing \n Volume tl-3580-review-51edc8_analytics-postgres-data Removed \n Network tl-3580-review-51edc8_default Removed "
    }
  ]
}
