## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T213848Z_019c8c4731ca_i4570-mutations-54d103d6e",
      "name": "i4570-mutations-54d103d6e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 97.033,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 0.82s\n=================================== FAILURES ===================================\nFAILED tests/unit/tasks/ball_detection/annotation/video/test_usage.py::test_masks_separate_completion_positions_origins_and_negatives\nFAILED tests/unit/tasks/ball_detection/visualization/review/test_quality.py::test_review_jump_positions_and_frame_states_are_row_aligned\n2 failed in 4.59s"
    },
    {
      "job_id": "20261212T213848Z_b46fc7bcf72f_i4570-ci-4651-54d103d6e",
      "name": "i4570-ci-4651-54d103d6e",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 1367.171,
      "log": "[local path]",
      "log_excerpt": "pr 49029285304 54d103d6e5034c2706ca177a6b68bee20b4a1e39 failure 1\npr non-shard jobs {'Check record-only paths': 'success', 'Lint': 'success', 'CPU lane plan': 'success', 'PostgreSQL analytics integration tests': 'failure'}\nn'], ['cpu-test-measurements-49029285304-shard-3', 'failed collection'], ['cpu-test-measurements-49029285304-shard-4', 'failed collection'], ['cpu-test-measurements-49029285304-shard-5', 'failed collection'], ['cpu-test-measurements-49029285304-shard-6', 'failed collection'], ['cpu-test-measurements-49029285304-shard-7', 'failed collection'], ['cpu-test-measurements-49029285304-shard-8', 'failed c\nmain 49029288618 c18f7448638b95400adfeae42dedfba7da1c7c2f failure 1\nmain non-shard jobs {'Check record-only paths': 'success', 'PostgreSQL analytics integration tests': 'failure', 'Lint': 'success', 'CPU lane plan': 'success'}\nn'], ['cpu-test-measurements-49029288618-shard-3', 'failed collection'], ['cpu-test-measurements-49029288618-shard-4', 'failed collection'], ['cpu-test-measurements-49029288618-shard-5', 'failed collection'], ['cpu-test-measurements-49029288618-shard-6', 'failed collection'], ['cpu-test-measurements-49029288618-shard-7', 'failed collection'], ['cpu-test-measurements-49029288618-shard-8', 'failed c\nPR failures 210 main failures 209 common 208 PR only 2 main only 1 new job failures {}\nPR-only failure tests/unit/tasks/ball_detection/data/test_teacher_masks.py::test_masks_preserve_review_facts_and_limit_both_teacher_heads main passed\nPR-only failure tests/unit/tasks/ball_detection/visualization/review/players/test_catalog.py::test_status_filter_and_raw_api_use_stable_clip_id main passed\nmain-only failure src/tennis_web/tests/test_statistics_copy.py::test_every_known_statistics_reason_has_japanese_copy PR passed"
    }
  ]
}
