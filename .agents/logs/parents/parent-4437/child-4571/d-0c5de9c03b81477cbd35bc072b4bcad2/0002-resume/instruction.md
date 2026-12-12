## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T195019Z_a40014734e97_i4571-web-inventory",
      "name": "i4571-web-inventory",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 461.404,
      "log": "[local path]",
      "log_excerpt": "100 Counter({'jpeg_bytes': 10852119897, 'jpeg_ranges': 65529, 'pts': 65529, 'target': 56839, 'context': 8690, 'clips': 100, 'same_inode': 100, 'different_inode_verified_by_hash': 0}) 178.29102014697855\n200 Counter({'jpeg_bytes': 21498338915, 'jpeg_ranges': 127640, 'pts': 127640, 'target': 110700, 'context': 16940, 'clips': 200, 'same_inode': 200, 'different_inode_verified_by_hash': 0}) 180.26280796597712\n300 Counter({'jpeg_bytes': 34116642875, 'jpeg_ranges': 196181, 'pts': 196181, 'target': 170141, 'context': 26040, 'clips': 300, 'same_inode': 300, 'different_inode_verified_by_hash': 0}) 181.56293107598322\n400 Counter({'jpeg_bytes': 48249976889, 'jpeg_ranges': 270921, 'pts': 270921, 'target': 234991, 'context': 35930, 'clips': 400, 'same_inode': 400, 'different_inode_verified_by_hash': 0}) 184.08048476098338\n500 Counter({'jpeg_bytes': 59919349008, 'jpeg_ranges': 335937, 'pts': 335937, 'target': 291377, 'context': 44560, 'clips': 500, 'same_inode': 500, 'different_inode_verified_by_hash': 0}) 186.04790276798303\n600 Counter({'jpeg_bytes': 70716726359, 'jpeg_ranges': 405158, 'pts': 405158, 'target': 351478, 'context': 53680, 'clips': 600, 'same_inode': 600, 'different_inode_verified_by_hash': 0}) 187.3975579549733\n700 Counter({'jpeg_bytes': 81879620183, 'jpeg_ranges': 469215, 'pts': 469215, 'target': 407025, 'context': 62190, 'clips': 700, 'same_inode': 700, 'different_inode_verified_by_hash': 0}) 189.28066464999574\n800 Counter({'jpeg_bytes': 94373498439, 'jpeg_ranges': 537732, 'pts': 537732, 'target': 466454, 'context': 71278, 'clips': 800, 'same_inode': 800, 'different_inode_verified_by_hash': 0}) 191.3869861709827\n900 Counter({'jpeg_bytes': 107248051503, 'jpeg_ranges': 607298, 'pts': 607298, 'target': 526800, 'context': 80498, 'clips': 900, 'same_inode': 900, 'different_inode_verified_by_hash': 0}) 192.79567167398636\n1000 Counter({'jpeg_bytes': 120929682606, 'jpeg_ranges': 683004, 'pts': 683004, 'target': 592466, 'context': 90538, 'clips': 1000, 'same_inode': 1000, 'different_inode_verified_by_hash': 0}) 194.9959220829769\nnew_inventory 8379f18b7494c42ad97ac567593d3e1aafbbd308e49be966c9c2bb19c0ebbe4c {'clips': 1034, 'jpeg_ranges': 705950, 'pts': 705950, 'target': 612390, 'context': 93560, 'same_inode': 1034, 'different_inode_verified_by_hash': 0, 'jpeg_bytes': 124882744772}\n\"val\": {\"clips\": 41, \"events\": 608}}, \"same\": {\"clips\": 1034, \"context\": 93560, \"different_inode_verified_by_hash\": 0, \"jpeg_bytes\": 124882744772, \"jpeg_ranges\": 705950, \"pts\": 705950, \"same_inode\": 1034, \"target\": 612390}, \"seconds\": 197.97029703197768, \"split_clips\": {\"test\": 155, \"train\": 724, \"val\": 155}, \"web_dataset_sha256\": \"ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\"}"
    },
    {
      "job_id": "20261212T195019Z_2618e3db7c70_i4571-pose-dependencies",
      "name": "i4571-pose-dependencies",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 435.979,
      "log": "[local path]",
      "log_excerpt": "d61157d06ebc05988e35eec0cd55dc16f167ecddd14c6\"}, \"pose_review_raw_tuples_sha256\": \"64a377b52864a938208f07ec6d77ea81d1a15437b4e7bb63e7d335b203a5844a\", \"seconds\": 173.6525762010133, \"stats\": {\"adopted\": 445498, \"frames\": 224362, \"pose_and_review_hashes_checked\": 943, \"raw\": 1694143, \"raw_boxes_only\": 59, \"raw_with_keypoints\": 442, \"same_payload_reused\": 442, \"sheets\": 11427, \"verified_unique\": 501}}"
    },
    {
      "job_id": "20261212T195020Z_f04ba14e64cb_i4571-web-regressions",
      "name": "i4571-web-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 575.161,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tasks/ball_detection/data/datasets/test_dataset.py::test_reader_rejects_image_index_errors[unknown_column-exactly offset and length]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[runtime_error-HTTP 503 Service Unavailable-True]\n0.00s teardown tests/unit/tasks/ball_detection/data/datasets/test_dataset.py::test_writer_failure_cannot_publish_partial_root\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[cli_error-403 unauthorized-False]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[invalid_output-schema invalid at frame 429-False]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[usage_limit-429 insufficient_quota; purchase more credits-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[timeout--True]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[runtime_error-HTTP 503 Service Unavailable-True]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[usage_limit-429 rate limit reached-True]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[capacity_blocked-storage unavailable-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[cli_error-403 unauthorized-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[invalid_output-schema invalid at frame 429-False]"
    }
  ]
}
