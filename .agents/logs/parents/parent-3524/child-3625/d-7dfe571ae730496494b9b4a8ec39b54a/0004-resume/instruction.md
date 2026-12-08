## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T154136Z_ec42cfb205d3_issue-3625-major-analytics",
      "name": "issue-3625-major-analytics",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 159.954,
      "log": "[local path]",
      "log_excerpt": "tests/integration/tennis_scene/analytics/test_reviewed_sequence_statistics.py . [ 96%]\n                                                                         [ 96%]\ntests/integration/tennis_scene/analytics/test_sequence_postgres.py ..... [ 96%]\n..................                                                       [ 99%]\ntests/integration/tennis_scene/analytics/test_statistics_postgres.py ... [ 99%]\n..                                                                       [100%]\n\n================= 747 passed, 8 warnings in 149.07s (0:02:29) ==================\n Container tennis-i3625-analytics-hctxnx-postgres-1 Stopping \n Container tennis-i3625-analytics-hctxnx-postgres-1 Stopped \n Container tennis-i3625-analytics-hctxnx-postgres-1 Removing \n Container tennis-i3625-analytics-hctxnx-postgres-1 Removed "
    },
    {
      "job_id": "20261205T154136Z_631484ee4330_issue-3625-major-prepush",
      "name": "issue-3625-major-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 252.608,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 74%]\n..................                                                       [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 79%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 440 passed in 247.95s (0:04:07) ========================\nPre-push pytest exited 0 in 252.45s"
    }
  ]
}
