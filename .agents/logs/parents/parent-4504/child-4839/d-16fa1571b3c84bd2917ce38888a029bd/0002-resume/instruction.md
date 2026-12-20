## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T060736Z_bf99574c49ac_tl4839-accept-d928990d5",
      "name": "tl4839-accept-d928990d5",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 406.969,
      "log": "[local path]",
      "log_excerpt": "generate strict\ngenerate best\n{'best_estimate': 474, 'strict': 2744}\nverify_match strict\n3412 108\nverify_match best\n3412 108\nrecord evidence and test incremental position support\nverified inputs {'point_outcome_gt_labels': 69, 'serve_attempts': 94, 'player_position_samples': 1580}\nuncited ends [2, 7, 10, 12, 20, 25, 31, 34, 36, 40, 42, 53, 63, 68] 56\nposition support restored with original IDs and fields 56\ndedicated DB cleanup checked"
    },
    {
      "job_id": "20261220T060736Z_ca6913ca0eed_tl4839-tests-d928990d5",
      "name": "tl4839-tests-d928990d5",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 667.049,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================= 210 passed in 271.16s (0:04:31) ========================\nPre-push pytest exited 0 in 276.26s\npytest status 0\n0.00s setup    src/tennis_web/tests/test_snapshots.py::test_snapshot_provenance_cannot_create_duplicate_web_cells\n0.00s setup    src/tennis_web/tests/test_snapshots.py::test_zone_population_changes_only_the_estimated_and_outside_play_slots\n0.00s teardown tests/unit/tennis_scene/analytics/test_geometry.py::test_geometry_reader_requires_matching_versions_and_one_bin_definition\n0.00s teardown tests/unit/tennis_scene/analytics/point_outcome/test_scoring.py::test_server_conflict_stops_and_anchor_handles_clip_side_change\n0.00s setup    src/tennis_web/tests/test_snapshots.py::test_legacy_interval_requires_regeneration_for_a_display_estimate\n============================ 1161 passed in 32.50s ============================="
    }
  ]
}
