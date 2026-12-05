## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T005740Z_1b39558fd37d_issue3494-review-postgres",
      "name": "issue3494-review-postgres",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 45.816,
      "log": "[local path]",
      "log_excerpt": "2.17s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_comparison_replay_and_statistics_ignore_replaced_scoring_references\n1.35s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_stores_a_held_start_with_its_later_serve_anchor[first_contact0-point_start_unresolved]\n1.32s call     tests/integration/tennis_scene/analytics/test_sequence_postgres.py::test_sequence_upgrade_replays_candidates_and_traces_a_held_point\n============================= 25 passed in 29.85s ==============================\n Container tennis-i3494-major-final-dd821c2f6-postgres-1 Stopping \n Container tennis-i3494-major-final-dd821c2f6-postgres-1 Stopped \n Container tennis-i3494-major-final-dd821c2f6-postgres-1 Removing \n Container tennis-i3494-major-final-dd821c2f6-postgres-1 Removed \n Volume tennis-i3494-major-final-dd821c2f6_analytics-postgres-data Removing \n Network tennis-i3494-major-final-dd821c2f6_default Removing \n Volume tennis-i3494-major-final-dd821c2f6_analytics-postgres-data Removed \n Network tennis-i3494-major-final-dd821c2f6_default Removed "
    },
    {
      "job_id": "20261205T005740Z_506a61ff3a15_issue3494-review-c23-absolute",
      "name": "issue3494-review-c23-absolute",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 56.285,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 566, in <module>\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 562, in main\n  File \"./knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py\", line 443, in compare_controls\n    raise ValueError(\"Unedited C21 projection differs from its fixed hash\")\nValueError: Unedited C21 projection differs from its fixed hash\n  \"status\": \"failed\",\n  \"error\": \"Unedited C21 projection differs from its fixed hash\","
    },
    {
      "job_id": "20261205T005740Z_2fe3f6d31b16_issue3494-review-prepush",
      "name": "issue3494-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 338.186,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 297 passed in 287.01s (0:04:47) ========================\nPre-push pytest exited 0 in 292.37s"
    }
  ]
}
