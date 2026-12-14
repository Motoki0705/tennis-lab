## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T094141Z_0e69099ebe5a_i4721-compare-ci-1ba8c0183",
      "name": "i4721-compare-ci-1ba8c0183",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 232.531,
      "log": "[local path]",
      "log_excerpt": "s/event_vlm/serving/test_video_chat.py\"], \"collection_events\": 88, \"postgres\": [\"tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\"], \"pg_summary\": [\"2026-12-13T09:25:48.4201658Z ==== 1 failed, 100 passed, 126 deselected, 17 warnings in 311.25s (0:05:11) ====\"], \"junit_failed\": 288, \"issues\": {}, \"all_distinct_failures\": 209}\ns/event_vlm/serving/test_video_chat.py\"], \"collection_events\": 88, \"postgres\": [\"tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows\"], \"pg_summary\": [\"2026-12-13T09:26:01.2247614Z ==== 1 failed, 100 passed, 126 deselected, 17 warnings in 323.96s (0:05:23) ====\"], \"junit_failed\": 288, \"issues\": {}, \"all_distinct_failures\": 209}\n{\"new_test_failures\": [], \"new_phases\": [], \"new_collections\": [], \"new_postgres\": [], \"main_only_failures\": [], \"main_only_phases\": [], \"pr_only_nodes\": 23, \"main_only_nodes\": 152, \"jobs\": {}, \"new_steps\": {}}\nNo new failures. Both manual workflows and their CI conclusions are recorded separately."
    }
  ]
}
