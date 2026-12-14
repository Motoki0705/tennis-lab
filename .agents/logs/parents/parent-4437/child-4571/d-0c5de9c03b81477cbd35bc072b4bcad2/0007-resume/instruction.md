## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T070938Z_af6194e3cdc8_i4571-merged-pose",
      "name": "i4571-merged-pose",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 379.631,
      "log": "[local path]",
      "log_excerpt": "web {'shared_shards': 96, 'rows_including_overlap': 61122, 'approvals': 96, 'clips': 50, 'frames': 31572, 'raw': 277856, 'adopted': 57531, 'sheets': 1592, 'keypoints': 46, 'boxes': 4} 77.4\nweb {'shared_shards': 195, 'rows_including_overlap': 129579, 'approvals': 195, 'clips': 100, 'frames': 65988, 'raw': 517602, 'adopted': 128562, 'sheets': 3334, 'keypoints': 95, 'boxes': 5} 146.1\nweb {'shared_shards': 294, 'rows_including_overlap': 182946, 'approvals': 294, 'clips': 150, 'frames': 92859, 'raw': 720556, 'adopted': 181449, 'sheets': 4699, 'keypoints': 144, 'boxes': 6} 186.8\nweb {'shared_shards': 393, 'rows_including_overlap': 239337, 'approvals': 393, 'clips': 200, 'frames': 121242, 'raw': 922765, 'adopted': 233033, 'sheets': 6140, 'keypoints': 193, 'boxes': 7} 227.2\nweb {'shared_shards': 491, 'rows_including_overlap': 293934, 'approvals': 491, 'clips': 250, 'frames': 149103, 'raw': 1137604, 'adopted': 282798, 'sheets': 7557, 'keypoints': 241, 'boxes': 9} 268.8\nweb verified {'shared_shards': 544, 'rows_including_overlap': 314301, 'approvals': 544, 'clips': 293, 'frames': 165360, 'raw': 1313296, 'adopted': 327995, 'sheets': 8381, 'keypoints': 251, 'boxes': 42}\ntracknet {'shared_shards': 98, 'rows_including_overlap': 20814, 'approvals': 98, 'clips': 50, 'frames': 10661, 'raw': 147495, 'adopted': 20999, 'sheets': 557, 'keypoints': 48, 'boxes': 2} 306.1\ntracknet verified {'shared_shards': 183, 'rows_including_overlap': 36903, 'approvals': 183, 'clips': 93, 'frames': 18760, 'raw': 253894, 'adopted': 36868, 'sheets': 982, 'keypoints': 90, 'boxes': 3}\nmeiji {'shared_shards': 96, 'rows_including_overlap': 37717, 'approvals': 96, 'clips': 50, 'frames': 19339, 'raw': 63153, 'adopted': 40415, 'sheets': 991, 'keypoints': 46, 'boxes': 4} 343.0\nmeiji {'shared_shards': 189, 'rows_including_overlap': 69312, 'approvals': 189, 'clips': 100, 'frames': 35978, 'raw': 117506, 'adopted': 72220, 'sheets': 1841, 'keypoints': 89, 'boxes': 11} 364.4\nmeiji verified {'shared_shards': 216, 'rows_including_overlap': 77150, 'approvals': 216, 'clips': 115, 'frames': 40242, 'raw': 126953, 'adopted': 80635, 'sheets': 2064, 'keypoints': 101, 'boxes': 14}\nc7d8cf1bca7d3\", \"pose_review_raw_tuples_sha256\": \"64a377b52864a938208f07ec6d77ea81d1a15437b4e7bb63e7d335b203a5844a\", \"seconds\": 370.89192017601454, \"verified\": {\"adopted\": 445498, \"approvals\": 943, \"boxes\": 59, \"clips\": 501, \"frames\": 224362, \"keypoints\": 442, \"raw\": 1694143, \"rows_including_overlap\": 428354, \"shared_shards\": 943, \"sheets\": 11427}, \"versions\": {\"partial\": 8, \"v1\": 442, \"v2\": 493}}"
    },
    {
      "job_id": "20261213T070938Z_c12bc7082f1c_i4571-merged-web",
      "name": "i4571-merged-web",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 122.39,
      "log": "[local path]",
      "log_excerpt": "100 Counter({'jpeg_bytes': 10852119897, 'jpeg_ranges': 65529, 'pts': 65529, 'target': 56839, 'context': 8690, 'clips': 100, 'same_inode': 100, 'different_inode_verified_by_hash': 0}) 82.48240806299145\n200 Counter({'jpeg_bytes': 21498338915, 'jpeg_ranges': 127640, 'pts': 127640, 'target': 110700, 'context': 16940, 'clips': 200, 'same_inode': 200, 'different_inode_verified_by_hash': 0}) 85.25450607901439\n300 Counter({'jpeg_bytes': 34116642875, 'jpeg_ranges': 196181, 'pts': 196181, 'target': 170141, 'context': 26040, 'clips': 300, 'same_inode': 300, 'different_inode_verified_by_hash': 0}) 87.9102445509925\n400 Counter({'jpeg_bytes': 48249976889, 'jpeg_ranges': 270921, 'pts': 270921, 'target': 234991, 'context': 35930, 'clips': 400, 'same_inode': 400, 'different_inode_verified_by_hash': 0}) 91.61394373798976\n500 Counter({'jpeg_bytes': 59919349008, 'jpeg_ranges': 335937, 'pts': 335937, 'target': 291377, 'context': 44560, 'clips': 500, 'same_inode': 500, 'different_inode_verified_by_hash': 0}) 93.93186697500641\n600 Counter({'jpeg_bytes': 70716726359, 'jpeg_ranges': 405158, 'pts': 405158, 'target': 351478, 'context': 53680, 'clips': 600, 'same_inode': 600, 'different_inode_verified_by_hash': 0}) 96.91065153499949\n700 Counter({'jpeg_bytes': 81879620183, 'jpeg_ranges': 469215, 'pts': 469215, 'target': 407025, 'context': 62190, 'clips': 700, 'same_inode': 700, 'different_inode_verified_by_hash': 0}) 99.33584280899959\n800 Counter({'jpeg_bytes': 94373498439, 'jpeg_ranges': 537732, 'pts': 537732, 'target': 466454, 'context': 71278, 'clips': 800, 'same_inode': 800, 'different_inode_verified_by_hash': 0}) 101.59684524300974\n900 Counter({'jpeg_bytes': 107248051503, 'jpeg_ranges': 607298, 'pts': 607298, 'target': 526800, 'context': 80498, 'clips': 900, 'same_inode': 900, 'different_inode_verified_by_hash': 0}) 104.09325777701451\n1000 Counter({'jpeg_bytes': 120929682606, 'jpeg_ranges': 683004, 'pts': 683004, 'target': 592466, 'context': 90538, 'clips': 1000, 'same_inode': 1000, 'different_inode_verified_by_hash': 0}) 106.91047110699583\nnew_inventory 8379f18b7494c42ad97ac567593d3e1aafbbd308e49be966c9c2bb19c0ebbe4c {'clips': 1034, 'jpeg_ranges': 705950, 'pts': 705950, 'target': 612390, 'context': 93560, 'same_inode': 1034, 'different_inode_verified_by_hash': 0, 'jpeg_bytes': 124882744772}\n\"val\": {\"clips\": 41, \"events\": 608}}, \"same\": {\"clips\": 1034, \"context\": 93560, \"different_inode_verified_by_hash\": 0, \"jpeg_bytes\": 124882744772, \"jpeg_ranges\": 705950, \"pts\": 705950, \"same_inode\": 1034, \"target\": 612390}, \"seconds\": 113.38257254599012, \"split_clips\": {\"test\": 155, \"train\": 724, \"val\": 155}, \"web_dataset_sha256\": \"ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\"}"
    },
    {
      "job_id": "20261213T070938Z_24f2abe6a9e2_i4571-merged-reviews-http",
      "name": "i4571-merged-reviews-http",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 135.02,
      "log": "[local path]",
      "log_excerpt": "HTTP 200 web {'clip_id': 'chat_annotation/0pIbqXVaV04__a692db01231f6d30__f000008053-000008832', 'frame': 2, 'raw_kind': 'boxes', 'track': 1, 'player': 'player_1', 'raw_joints': 0, 'adopted_joints': 17}\nHTTP 200 web {'clip_id': 'chat_annotation/-6UwVW0DeO4__f056b9d6649bee3a__f000000496-000000821', 'frame': 2, 'raw_kind': 'keypoints', 'track': 1, 'player': 'player_1', 'raw_joints': 17, 'adopted_joints': 17}\nHTTP 200 tracknet {'clip_id': 'tracknet/game2/Clip5', 'frame': 2, 'raw_kind': 'boxes', 'track': 1, 'player': 'player_1', 'raw_joints': 0, 'adopted_joints': 17}\nHTTP 200 tracknet {'clip_id': 'tracknet/game1/Clip1', 'frame': 2, 'raw_kind': 'keypoints', 'track': 1, 'player': 'player_1', 'raw_joints': 17, 'adopted_joints': 17}\nHTTP 200 meiji {'clip_id': 'meiji/video_000/clip_010/cam0', 'frame': 2, 'raw_kind': 'boxes', 'track': 1, 'player': 'player_1', 'raw_joints': 0, 'adopted_joints': 17}\nHTTP 200 meiji {'clip_id': 'meiji/video_000/clip_004/cam1', 'frame': 2, 'raw_kind': 'keypoints', 'track': 1, 'player': 'player_1', 'raw_joints': 17, 'adopted_joints': 17}\n \"frame\": 2, \"player\": \"player_1\", \"raw_joints\": 17, \"raw_kind\": \"keypoints\", \"track\": 1}, {\"adopted_joints\": 17, \"clip_id\": \"meiji/video_000/clip_010/cam0\", \"frame\": 2, \"player\": \"player_1\", \"raw_joints\": 0, \"raw_kind\": \"boxes\", \"track\": 1}, {\"adopted_joints\": 17, \"clip_id\": \"meiji/video_000/clip_004/cam1\", \"frame\": 2, \"player\": \"player_1\", \"raw_joints\": 17, \"raw_kind\": \"keypoints\", \"track\": 1}]}"
    },
    {
      "job_id": "20261213T070939Z_ac2725810ea1_i4571-merged-regressions",
      "name": "i4571-merged-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 451.846,
      "log": "[local path]",
      "log_excerpt": "0.00s teardown tests/unit/tasks/ball_detection/dataset_statistics/test_statistics.py::test_invalid_settings_fail_explicitly[grid_x-0]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[invalid_output-schema invalid at frame 429-False]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[cli_error-403 unauthorized-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[runtime_error-HTTP 503 Service Unavailable-True]\n0.00s teardown tests/unit/tasks/person_tracking/review/test_review.py::test_axis_or_observation_mask_conflicts_fail_closed[pts]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[cli_error-403 unauthorized-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[capacity_blocked-storage unavailable-False]\n0.00s teardown tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[timeout--True]\n0.00s teardown tests/unit/tasks/person_tracking/review/test_review.py::test_axis_or_observation_mask_conflicts_fail_closed[selected]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[capacity_blocked-storage unavailable-False]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[timeout--True]\n0.00s call     tests/unit/tasks/event_vlm/web_events/test_retry.py::test_retry_only_transient_runner_failures[invalid_output-schema invalid at frame 429-False]"
    },
    {
      "job_id": "20261213T070939Z_08b22276cf52_i4571-merged-prepush",
      "name": "i4571-merged-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 258.575,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 374 passed in 254.02s (0:04:14) ========================\nPre-push pytest exited 0 in 258.41s"
    }
  ]
}
