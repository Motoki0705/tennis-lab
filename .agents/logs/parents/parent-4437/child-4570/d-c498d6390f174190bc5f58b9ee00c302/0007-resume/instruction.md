## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T223403Z_b7baa0bd3c22_i4570-ci-4651-0537776b1",
      "name": "i4570-ci-4651-0537776b1",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1365.076,
      "log": "[local path]",
      "log_excerpt": "pr PostgreSQL failure ['tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows']\npr non-shard jobs {'Check record-only paths': 'success', 'PostgreSQL analytics integration tests': 'failure', 'Lint': 'success', 'CPU lane plan': 'success'}\npr shards 11 results 27521 counts {'passed': 27197, 'failed': 209, 'skipped': 115} issues []\nmain 49034810758 ffb1ff67444b44fb853e40bf3bc84761b4e976a3 failure 1\nmain collection failures 8 across shards {11: 8}\nmain PostgreSQL failure ['tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows']\nmain non-shard jobs {'Check record-only paths': 'success', 'Lint': 'success', 'CPU lane plan': 'success', 'PostgreSQL analytics integration tests': 'failure'}\nmain shards 11 results 27521 counts {'passed': 27197, 'failed': 209, 'skipped': 115} issues []\nNew collection failures [] main only ['tests/unit/tasks/event_vlm/serving/test_generation.py', 'tests/unit/tasks/event_vlm/serving/test_ui_comparison.py', 'tests/unit/tasks/event_vlm/serving/test_video_chat.py'] new PostgreSQL []\nPR failures 209 main failures 209 common 208 PR only 1 main only 1 new job failures {}\nPR-only failure tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_status_filter_and_raw_api_use_stable_clip_id main passed\nmain-only failure src/tennis_web/tests/test_statistics_copy.py::test_every_known_statistics_reason_has_japanese_copy PR passed"
    }
  ]
}
