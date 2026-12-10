## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T232824Z_fe00f706157c_scene-store-match-api-with-test-deps",
      "name": "scene-store-match-api-with-test-deps",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 265.675,
      "log": "[local path]",
      "log_excerpt": "clips\t69\npoints\t69\nball_events\t913\nserve_attempts\t94\nshot_hitter_estimates\t330\nshot_geometry_features\t330\nplayer_identity_maps\t276\nteam_pair_assignments\t253\nplayer_position_samples\t1580\npoint_outcome_gt_labels\t69\npoint_score_predictions\t0\nmetric_snapshots\t3412"
    },
    {
      "job_id": "20261207T232854Z_c2224011faaa_scene-store-cpu-collected-suite",
      "name": "scene-store-cpu-collected-suite",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 415.552,
      "log": "[local path]",
      "log_excerpt": "ERROR tests/unit/knowledge/test_sequence_assessment.py::test_reference_reads_only_the_requested_population_in_one_batch[confirmation-splits1]\nERROR tests/unit/knowledge/test_sequence_assessment.py::test_selection_uses_all_seeds_and_confirms_the_union\nERROR tests/unit/knowledge/test_sequence_assessment.py::test_shift_counts_supported_destinations_and_retains_same_contact_ids\nERROR tests/unit/knowledge/test_sequence_assessment.py::test_confirmation_claim_forbids_a_second_reference_read\nERROR tests/unit/knowledge/test_sequence_assessment.py::test_confirmation_archive_pin_binds_receipts_and_schema_but_not_physical_growth\nERROR tests/unit/knowledge/test_sequence_recovery.py::test_replay_trims_and_records_rss_after_each_completed_condition\nERROR tests/unit/knowledge/test_sequence_recovery.py::test_recovery_reads_only_the_approved_missing_condition\nERROR tests/unit/knowledge/test_sequence_recovery.py::test_mismatched_recovery_input_stops_before_dp[edits_sha256]\nERROR tests/unit/knowledge/test_sequence_recovery.py::test_mismatched_recovery_input_stops_before_dp[observation_sha256]\nERROR tests/unit/knowledge/test_sequence_recovery.py::test_mismatched_recovery_input_stops_before_dp[observation_contents_sha256]\nERROR tests/unit/knowledge/test_sequence_recovery.py::test_mismatched_recovery_input_stops_before_dp[player_evidence_sha256]\n======= 1 failed, 1201 passed, 1 skipped, 14 errors in 412.08s (0:06:52) ======="
    }
  ]
}
