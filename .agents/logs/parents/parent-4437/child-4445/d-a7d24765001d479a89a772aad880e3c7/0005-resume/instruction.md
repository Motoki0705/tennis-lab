## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T154747Z_3e45c87de0da_i4445-web-readback-main",
      "name": "i4445-web-readback-main",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4584.017,
      "log": "[local path]",
      "log_excerpt": "frames_with_source_pts\": 705950, \"frames_with_nonempty_notes\": 49699, \"target_reviewed_empty_without_notes\": 144577, \"target_reviewed_empty_with_notes\": 14343}, \"web_drive\": {\"frames\": 251292, \"native_points\": 196420, \"points_with_support\": 4381, \"frames_with_source_pts\": 0, \"frames_with_nonempty_notes\": 11085, \"target_reviewed_empty_without_notes\": 26750, \"target_reviewed_empty_with_notes\": 4}}}}\n\nreal\t40m59.996s\nuser\t115m6.151s\nsys\t3m28.152s\n{\"dataset\": \"web\", \"structure\": {\"annotations:.jsonl\": 1534, \"clips.jsonl:.jsonl\": 1, \"shards:.bin\": 1534, \"shards:.npz\": 1534, \"splits.json:.json\": 1, \"hashes.json:.json\": 1}, \"forbidden_fields\": []}\n{\"unit\": \"data/ball_detection/web\", \"action\": \"would_index\", \"bytes\": 168380414495, \"files\": 4605, \"sha256_tree\": \"f5ca7e5ef778a57e02841e83b0a1de500a9b892fbe4d34e0102bb6fcc07ae5cc\"}\n{\"unit\": \"data/ball_detection/web\", \"action\": \"indexed\", \"bytes\": 168380414495, \"files\": 4605, \"sha256_tree\": \"f5ca7e5ef778a57e02841e83b0a1de500a9b892fbe4d34e0102bb6fcc07ae5cc\"}\n\nreal\t35m23.894s\nuser\t4m20.030s\nsys\t2m55.091s"
    },
    {
      "job_id": "20261212T155506Z_39f43d622ac0_i4445-hosted-ci-compare",
      "name": "i4445-hosted-ci-compare",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1206.671,
      "log": "[local path]",
      "log_excerpt": "{\"base_failures\": 216, \"base_issues\": [], \"baseline_failures_absent\": 0, \"candidate_failures\": 217, \"candidate_issues\": [], \"new_failures\": [[\"FAILED\", \"tests/e2e/agents_ops/test_merge_gate_service.py::test_git_sync_during_merge_wait_neither_stops_the_controller_nor_the_waiter[claude]\"]]}"
    }
  ]
}
